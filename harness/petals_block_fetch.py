"""Fetch only a block's tensors for a Petals server, as Kafila fetches its blocks.

Installed into Petals by petals-provision.sh as petals/server/block_fetch.py,
and called from the one place Petals downloads a checkpoint file for a block
(server/from_pretrained.py, _load_state_dict_from_repo_file), in place of the
download. Petals fetches every file that holds any of a block's tensors, whole:
for Llama-3.3-70B, 5 GB files of two or three blocks each, so a server holding
twenty blocks downloads and stores the blocks either side of its span too.

Here the file's safetensors header is read by HTTP range, then only the tensors
named block_prefix* are fetched, also by range, into a file of their own at
CACHE_DIR/kafila-blocks/<repo>/<revision>/<block_prefix><file>, which Petals
then loads exactly as it loads the whole file (safetensors.safe_open, keeping
the block's keys). The tensors, their dtype and their bytes are the published
ones. Which blocks a server takes, how it loads and converts them, and how it
serves them are all Petals' own and unchanged.
"""
import json
import os
import struct
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import requests
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

WORKERS = int(os.environ.get("PETALS_FETCH_WORKERS", "8"))
CHUNK = 64 << 20


def _get(url, headers, start, end, attempts=6):
    for i in range(attempts):
        try:
            r = requests.get(url, headers=dict(headers, Range=f"bytes={start}-{end}"), timeout=120)
            r.raise_for_status()
            if len(r.content) != end - start + 1:
                raise IOError(f"asked for {end - start + 1} bytes, got {len(r.content)}")
            return r.content
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def block_path(model_name, filename, block_prefix, revision, cache_dir):
    return os.path.join(cache_dir, "kafila-blocks", model_name.replace("/", "--"), revision or "main",
                        block_prefix + filename)


def fetch_block(model_name, filename, block_prefix, *, revision, token, cache_dir, max_disk_space=None):
    """The path of a safetensors file holding the block's tensors from filename."""
    path = block_path(model_name, filename, block_prefix, revision, cache_dir)
    if os.path.exists(path):
        return path
    url = hf_hub_url(model_name, filename, revision=revision)
    headers = build_hf_headers(token=token)
    hlen = struct.unpack("<Q", _get(url, headers, 0, 7))[0]
    header = json.loads(_get(url, headers, 8, 8 + hlen - 1))
    data_start = 8 + hlen
    keys = sorted((k for k in header if k != "__metadata__" and k.startswith(block_prefix)),
                  key=lambda k: header[k]["data_offsets"][0])
    if not keys:
        raise RuntimeError(f"{filename} holds no tensor named {block_prefix}*")

    # The block's tensors, laid end to end in a file of their own.
    new, at, jobs = {}, 0, []
    for k in keys:
        a, b = header[k]["data_offsets"]
        new[k] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"], "data_offsets": [at, at + b - a]}
        for c in range(a, b, CHUNK):
            jobs.append((data_start + c, data_start + min(c + CHUNK, b) - 1, at + c - a))
        at += b - a
    if "__metadata__" in header:
        new["__metadata__"] = header["__metadata__"]
    body = json.dumps(new, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)

    from petals.utils.disk_cache import free_disk_space_for
    free_disk_space_for(len(body) + at + 8, cache_dir=cache_dir, max_disk_space=max_disk_space)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    out_start = 8 + len(body)
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(body)) + body)
        f.truncate(out_start + at)
        # At most two chunks per worker in memory at once.
        with ThreadPoolExecutor(WORKERS) as pool:
            pending, queue = set(), list(jobs)
            while queue or pending:
                while queue and len(pending) < 2 * WORKERS:
                    s, e, to = queue.pop(0)
                    pending.add(pool.submit(lambda s=s, e=e, to=to: (to, _get(url, headers, s, e))))
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    to, raw = fut.result()
                    f.seek(out_start + to)
                    f.write(raw)
    os.replace(tmp, path)
    return path
