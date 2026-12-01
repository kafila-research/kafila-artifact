"""N generations at once against a running head, reported per client and total.

Aggregate is the tokens the session produced over the wall clock of the whole
batch, not the sum of the individual rates: what matters is how much came out
while the session was busy, and clients that finish early would otherwise
flatter it.

Each client streams, exactly as ask.py does. That is not a detail -- the point
of asking several at once is that a ring spends most of a circuit on the
network, so one request's dead time is another's opportunity. Showing that means
measuring when tokens arrive, not only how many did.
"""
import concurrent.futures as cf
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream import complete, options  # noqa: E402

# ask_many.py URL TOKENS CLIENTS PROMPT [TEMPERATURE] [SEED]
url, tokens, n, prompt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if prompt.startswith("@"):  # a prompt in a file: a rendered chat template has newlines
    prompt = open(prompt[1:]).read()
temperature = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 7
opts = options(tokens, temperature, seed)


def one(i):
    """One streamed generation. Never raises: a client that fails is reported
    as a failed client, because a batch where one of four died is a different
    result from a batch that did not run, and pool.map would turn either into
    the same empty output."""
    try:
        r = complete(url, prompt, opts, int(os.environ.get("RUN_CAP_S") or 600))
    except Exception as e:                       # noqa: BLE001 -- reported, not raised
        return {"client": i, "error": str(e), "tokens": 0, "seconds": 0, "tok_s": 0}
    r.pop("text", None)
    r.pop("options", None)
    return {"client": i, **r}


start = time.time()
with cf.ThreadPoolExecutor(max_workers=n) as pool:
    rs = list(pool.map(one, range(n)))
wall = time.time() - start

ok = [r for r in rs if not r.get("error") and r["tokens"]]
total = sum(r["tokens"] for r in ok)
ttfts = sorted(r["ttft_s"] for r in ok if r.get("ttft_s") is not None)

print(json.dumps({
    "concurrency": n,
    "clients_ok": len(ok),
    "clients": len(rs),
    "wall_s": round(wall, 3),
    "tokens_total": total,
    "aggregate_tok_s": round(total / wall, 2) if wall > 0 else 0,
    # The per-client rate is what each caller sees, and it should fall as
    # concurrency rises even while the aggregate climbs. Reporting both is what
    # distinguishes a session absorbing load from one merely slowing down.
    "per_client_tok_s": round(total / wall / len(ok), 2) if ok and wall > 0 else 0,
    "ttft_median_s": ttfts[len(ttfts) // 2] if ttfts else None,
    "options": opts,
    "per_client": rs,
}))
