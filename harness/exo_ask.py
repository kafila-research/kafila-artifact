"""Generations against a legacy exo node, timed from the client's side.

    exo_ask.py run   URL MODEL TOKENS 1       PROMPT [TEMPERATURE]
    exo_ask.py batch URL MODEL TOKENS CLIENTS PROMPT [TEMPERATURE]

run prints one generation as ask.py does; batch prints CLIENTS at once as
ask_many.py does, a batch of one included, so merge_sessions.py and report.py
read exo's sessions as they read Kafila's.

exo streams OpenAI-style chunks with no token counts. Each chunk is one
decoding step, which matched exo's own completion_tokens on every request
checked (8 of 8 on Llama-3.2-1B), so tokens are the chunks that arrived. exo
counts the end-of-turn token as one, and a reply that ended on it rather than
on the node's --max-generate-tokens is marked by finish_reason "stop": the
sweep asks for replies long enough that every run should end on "length".
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

mode, url, model, tokens, clients, prompt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
temperature = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
# exo takes no per-request length: the node's --max-generate-tokens caps it.
opts = {"temperature": temperature, "max_generate_tokens": tokens}


def one(i):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": temperature, "stream": True})
    t0 = time.time()
    first, chunks, text, finish, error = None, 0, [], None, None
    try:
        proc = subprocess.Popen(
            ["curl", "-sN", "--max-time", os.environ.get("EXO_ASK_MAX_S", "900"), "-X", "POST", url + "/v1/chat/completions",
             "-H", "Content-Type: application/json", "-d", body],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("data:"):
                if line.startswith("{") and "error" in line:
                    error = line[:300]
                continue
            try:
                msg = json.loads(line[5:])
            except ValueError:
                continue
            choice = (msg.get("choices") or [{}])[0]
            chunks += 1
            text.append((choice.get("delta") or {}).get("content", ""))
            if first is None:
                first = time.time() - t0
            finish = choice.get("finish_reason") or finish
        proc.wait()
    except Exception as e:                       # noqa: BLE001 -- reported, not raised
        error = str(e)
    dt = time.time() - t0
    return {
        "client": i,
        "tokens": chunks,
        "counted_from": "stream_chunks",
        "finish_reason": finish,
        "seconds": round(dt, 3),
        "ttft_s": round(first, 3) if first is not None else None,
        "decode_tok_s": round((chunks - 1) / (dt - first), 2) if first and dt > first and chunks > 1 else None,
        "tok_s": round(chunks / dt, 2) if dt > 0 else 0,
        "text": "".join(text),
        "error": error,
    }


if mode == "run":
    r = one(0)
    r["options"] = opts
    print(json.dumps(r))
    raise SystemExit

start = time.time()
with cf.ThreadPoolExecutor(max_workers=clients) as pool:
    rs = list(pool.map(one, range(clients)))
wall = time.time() - start
for r in rs:
    r.pop("text", None)
ok = [r for r in rs if not r.get("error") and r["tokens"]]
total = sum(r["tokens"] for r in ok)
ttfts = sorted(r["ttft_s"] for r in ok if r.get("ttft_s") is not None)
print(json.dumps({
    "concurrency": clients,
    "clients_ok": len(ok),
    "clients": len(rs),
    "wall_s": round(wall, 3),
    "tokens_total": total,
    "aggregate_tok_s": round(total / wall, 2) if wall > 0 else 0,
    "per_client_tok_s": round(total / wall / len(ok), 2) if ok and wall > 0 else 0,
    "ttft_median_s": ttfts[len(ttfts) // 2] if ttfts else None,
    "options": opts,
    "per_client": rs,
}))
