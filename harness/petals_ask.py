"""A session's measurements against a private Petals swarm, from one client.

    petals_ask.py PEERS REPO TOKENS PROMPT TEMPERATURE DEVICE REPEATS "LOADS"

Petals has no HTTP API: a client holds the embeddings and the output layer
itself and drives each step through the servers. So this is one process that
loads the client once, warms it, then measures as ask.py and ask_many.py do:
REPEATS generations in turn, then each load in LOADS at once, one thread and one
inference session per client. It prints one JSON object: {"warm", "runs",
"loads"}, each run and batch in the shape the Kafila clients print.

Each generation is the prompt (with the model's chat template, as exo applies
it) then TOKENS steps of one token, so every run produces exactly TOKENS and
the first step is the time to first token. The client runs in fp16 on DEVICE,
as the servers do.
"""
import concurrent.futures as cf
import json
import os
import sys
import tempfile
import threading
import time

import torch
from transformers import AutoTokenizer

from petals import AutoDistributedModelForCausalLM

peers, repo, tokens, prompt = sys.argv[1].split(","), sys.argv[2], int(sys.argv[3]), sys.argv[4]
temperature, device = float(sys.argv[5]), sys.argv[6]
repeats, loads = int(sys.argv[7]), [int(x) for x in sys.argv[8].split()]
CAP_S = float(__import__("os").environ.get("RUN_CAP_S") or 0)
opts = {"max_new_tokens": tokens, "temperature": temperature, "do_sample": temperature > 0}

def tokenizer(repo):
    """The model's tokenizer, readable by the tokenizers Petals pins.

    Petals pins transformers 4.43.1 and so tokenizers below 0.20, which cannot
    read a tokenizer.json written by a later one: that writes each BPE merge as
    a pair where the older format has one space-joined string. Byte-level
    merges never hold a literal space, so joining each pair is exact. The
    tokenizer files are copied, converted where needed, and loaded from there.
    """
    from huggingface_hub import snapshot_download
    src = snapshot_download(repo, allow_patterns=["tokenizer*", "special_tokens_map.json", "generation_config.json"])
    dst = tempfile.mkdtemp(prefix="petals-tok-")
    for name in os.listdir(src):
        data = open(os.path.join(src, name), "rb").read()
        if name == "tokenizer.json":
            t = json.loads(data)
            merges = (t.get("model") or {}).get("merges") or []
            if merges and isinstance(merges[0], list):
                assert not any(" " in a or " " in b for a, b in merges), "a merge holds a space"
                t["model"]["merges"] = [f"{a} {b}" for a, b in merges]
                data = json.dumps(t).encode()
        open(os.path.join(dst, name), "wb").write(data)
    return AutoTokenizer.from_pretrained(dst)


tok = tokenizer(repo)
model = AutoDistributedModelForCausalLM.from_pretrained(repo, initial_peers=peers, torch_dtype=torch.float16)
model = model.to(device)
# The client's own compute, timed per step: it holds the embeddings, the final
# norm and the output layer, and runs them for every token, as Kafila's head
# does within its stage. Each module is timed from entry until the device is
# done, per thread, since each concurrent client is a thread. MPS cannot be
# synchronized from two threads at once (Metal asserts on a command buffer
# committed twice), so on a Mac the client's compute is timed only while one
# client runs; CUDA times it under load too.
_local = threading.local()
_timing = {"on": True}


def _sync():
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def _pre(module, args):
    if not _timing["on"]:
        _local.t0 = None
        return
    _sync()
    _local.t0 = time.perf_counter()


def _post(module, args, out):
    if getattr(_local, "t0", None) is None:
        return
    _sync()
    _local.client_ms = getattr(_local, "client_ms", 0.0) + (time.perf_counter() - _local.t0) * 1000


for m in (model.model.embed_tokens, model.model.norm, model.lm_head):
    m.register_forward_pre_hook(_pre)
    m.register_forward_hook(_post)

inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                 return_tensors="pt").to(device)


def one(i):
    t0 = time.time()
    first, out, error = None, [], None
    steps, client = [], []      # each decode step: its whole time, and the client's own compute in it
    try:
        sample = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with model.inference_session(max_length=inputs.shape[1] + tokens) as sess:
            # One unpadded prompt, so every position is attended to; generate
            # will not infer that on every device (MPS refuses).
            ids = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=1, session=sess, **sample)
            first = time.time() - t0
            out.append(int(ids[0, -1]))
            for _ in range(tokens - 1):
                # RUN_CAP_S bounds a run's wall time, as for exo and Kafila;
                # a run that reaches it is measured over what it produced.
                if CAP_S and time.time() - t0 >= CAP_S:
                    break
                # A resumed session hands generate every token so far
                # (session.output_ids), so the mask covers them all.
                mask = torch.ones_like(sess.output_ids)
                _local.client_ms, s0 = 0.0, time.perf_counter()
                ids = model.generate(None, attention_mask=mask, max_new_tokens=1, session=sess, **sample)
                steps.append(round((time.perf_counter() - s0) * 1000, 3))
                if _timing["on"]:
                    client.append(round(_local.client_ms, 3))
                out.append(int(ids[0, -1]))
    except Exception as e:                       # noqa: BLE001 -- reported, not raised
        error = f"{type(e).__name__}: {e}"[:300]
    dt = time.time() - t0
    n = len(out)
    return {
        "client": i, "tokens": n, "counted_from": "steps",
        "finish_reason": "length" if n == tokens else ("cap" if CAP_S and dt >= CAP_S else None),
        "prompt_tokens": int(inputs.shape[1]),
        "seconds": round(dt, 3),
        "ttft_s": round(first, 3) if first is not None else None,
        "decode_tok_s": round((n - 1) / (dt - first), 2) if first and dt > first and n > 1 else None,
        "tok_s": round(n / dt, 2) if dt > 0 else 0,
        "decode_steps_ms": steps, "client_compute_ms": client,
        "text": tok.decode(out),
        "error": error,
    }


def batch(clients):
    _timing["on"] = clients == 1 or not device.startswith("mps")
    start = time.time()
    with cf.ThreadPoolExecutor(max_workers=clients) as pool:
        rs = list(pool.map(one, range(clients)))
    wall = time.time() - start
    for r in rs:
        r.pop("text", None)
    ok = [r for r in rs if not r.get("error") and r["tokens"]]
    total = sum(r["tokens"] for r in ok)
    ttfts = sorted(r["ttft_s"] for r in ok if r.get("ttft_s") is not None)
    return {
        "concurrency": clients, "clients_ok": len(ok), "clients": len(rs),
        "wall_s": round(wall, 3), "tokens_total": total,
        "aggregate_tok_s": round(total / wall, 2) if wall > 0 else 0,
        "per_client_tok_s": round(total / wall / len(ok), 2) if ok and wall > 0 else 0,
        "ttft_median_s": ttfts[len(ttfts) // 2] if ttfts else None,
        "options": opts, "per_client": rs,
    }


warm = one(-1)
runs = []
for _ in range(repeats):
    r = one(0)
    r["options"] = opts
    runs.append(r)
print(json.dumps({"warm": warm, "runs": runs, "loads": [batch(c) for c in loads]}))
