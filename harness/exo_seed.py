"""Put a node's layers, and only those, where exo looks for its weights.

    exo_seed.py REPO EXO_HOME START END N_LAYERS [--fp16]

exo fetches every checkpoint file that holds any of a node's layers, whole: for
Llama-3.3-70B, 5 GB files of two or three layers each, so a node downloads and
stores the layers either side of its share too. Kafila fetches only the bytes of
the tensors it serves, by HTTP range. This does the same for exo, without
changing exo.

exo downloads a file only if it is missing from EXO_HOME/downloads/<repo>, and
checks a hash only on what it downloads, so a file written there is used as is.
Each file is written at its own name and full size, but sparse: the header, then
only the tensors of layers START..END (inclusive, of N_LAYERS) and those outside
any layer (embedding, final norm, output layer, which exo loads on every node),
each at its own offset. The rest of the file is a hole that takes no disk and is
never read: exo's loader drops every layer outside the node's shard before it
touches a tensor (exo/inference/tinygrad/tinygrad_helpers.py, load). What exo
loads is byte for byte what it would have loaded from the whole file.

Which tensors a file already holds is kept beside it (.kafila-seeded/<file>.json),
so a later session that gives the node other layers fetches only the ones it
lacks, and a tensor is never read from a hole.

--fp16 is for nodes whose tinygrad cannot cast bf16 to fp16 as it loads
(exo-provision.sh marks them). There the cast is done here instead, the same one
(bf16 widened to fp32, then rounded to the nearest fp16, ties to even): the
header says F16, padded to its original length so every offset holds, and each
bf16 tensor is written as fp16. What exo holds in memory is what its own cast
would have produced; only the cast is moved.
"""
import json
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

WORKERS = int(os.environ.get("EXO_SEED_WORKERS", "8"))
CHUNK = 64 << 20


def get(url, start=None, end=None, attempts=6):
    """Bytes start..end (inclusive) of url, or the whole body."""
    for i in range(attempts):
        req = urllib.request.Request(url)
        if start is not None:
            req.add_header("Range", f"bytes={start}-{end}")
        if os.environ.get("HF_TOKEN"):
            req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            if start is not None and len(body) != end - start + 1:
                raise IOError(f"asked for {end - start + 1} bytes, got {len(body)}")
            return body
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def needed(key, start, end):
    """Whether a tensor belongs to this node's layers, or to no layer at all."""
    if ".layers." in key:
        n = int(key.split(".layers.")[1].split(".")[0])
        return start <= n <= end
    return True


def to_fp16(raw):
    bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32).astype(np.float16).tobytes()  # round to nearest even


def seed_file(url, path, keys_wanted, fp16):
    hlen = struct.unpack("<Q", get(url, 0, 7))[0]
    header = json.loads(get(url, 8, 8 + hlen - 1))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    data_start = 8 + hlen
    size = data_start + max(v["data_offsets"][1] for v in tensors.values())

    mode = "fp16" if fp16 else "original"
    side = os.path.join(os.path.dirname(path), ".kafila-seeded", os.path.basename(path) + ".json")
    os.makedirs(os.path.dirname(side), exist_ok=True)
    have = set()
    if os.path.exists(path) and os.path.exists(side):
        s = json.load(open(side))
        if s.get("mode") == mode and s.get("size") == size:
            have = set(s["tensors"])
    if not have:
        # A new file, or one not written by this seeder: start it afresh.
        with open(path, "wb") as f:
            f.truncate(size)
    want = sorted((k for k in tensors if k in keys_wanted and k not in have),
                  key=lambda k: tensors[k]["data_offsets"][0])
    if not want and have:
        print("present", os.path.basename(path), len(have), "tensors")
        return 0

    with open(path, "r+b") as f:
        new = dict(header)
        if fp16:
            new = {k: (dict(v, dtype="F16") if k != "__metadata__" and v["dtype"] == "BF16" else v)
                   for k, v in header.items()}
        body = json.dumps(new, separators=(",", ":")).encode()
        assert len(body) <= hlen, "the converted header is longer than the original"
        f.seek(0)
        f.write(struct.pack("<Q", hlen) + body + b" " * (hlen - len(body)))

    # Each tensor in chunks, fetched in parallel; a tensor is recorded as held
    # only once all of it is written.
    jobs = []
    for k in want:
        a, b = tensors[k]["data_offsets"]
        for c in range(a, b, CHUNK):
            jobs.append((k, c, min(c + CHUNK, b)))
    left = {k: 0 for k in want}
    for k, a, b in jobs:
        left[k] += 1
    fetched = 0

    def one(job):
        k, a, b = job
        raw = get(url, data_start + a, data_start + b - 1)
        if fp16 and tensors[k]["dtype"] == "BF16":
            raw = to_fp16(raw)
        return job, raw

    # At most two chunks per worker in memory at once (about 1 GiB at 8
    # workers), so seeding never competes with exo for the host's memory.
    with open(path, "r+b") as f, ThreadPoolExecutor(WORKERS) as pool:
        pending, queue = set(), list(jobs)
        while queue or pending:
            while queue and len(pending) < 2 * WORKERS:
                pending.add(pool.submit(one, queue.pop(0)))
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                (k, a, b), raw = fut.result()
                f.seek(data_start + a)
                f.write(raw)
                fetched += len(raw)
                left[k] -= 1
                if left[k] != 0:
                    continue
                have.add(k)
                f.flush()
                os.fsync(f.fileno())
                with open(side + ".tmp", "w") as s:
                    json.dump({"mode": mode, "size": size, "tensors": sorted(have)}, s)
                os.replace(side + ".tmp", side)
    print("fetched", os.path.basename(path), len(want), "tensors,", fetched >> 20, "MiB", flush=True)
    return fetched


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fp16 = "--fp16" in sys.argv
    repo, home, start, end, n_layers = args[0], args[1], int(args[2]), int(args[3]), int(args[4])
    base = f"https://huggingface.co/{repo}/resolve/main/"
    dest = os.path.join(home, "downloads", repo.replace("/", "--"))
    os.makedirs(dest, exist_ok=True)
    try:
        weight_map = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    except Exception:
        weight_map = None  # a single-file checkpoint
    if weight_map is None:
        hlen = struct.unpack("<Q", get(base + "model.safetensors", 0, 7))[0]
        keys = [k for k in json.loads(get(base + "model.safetensors", 8, 8 + hlen - 1)) if k != "__metadata__"]
        weight_map = {k: "model.safetensors" for k in keys}

    files = {}
    for k, name in weight_map.items():
        if needed(k, start, end):
            files.setdefault(name, set()).add(k)
    t0, total = time.time(), 0
    for name in sorted(files):
        total += seed_file(base + name, os.path.join(dest, name), files[name], fp16)
    print(f"seeded layers {start} to {end} of {n_layers} ({'fp16' if fp16 else 'as published'}) "
          f"in {len(files)} file(s), {total >> 20} MiB fetched in {time.time() - t0:.0f}s, into {dest}")


if __name__ == "__main__":
    main()
