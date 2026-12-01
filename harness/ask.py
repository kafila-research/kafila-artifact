"""One generation against a running head, timed from the client's side.

    ask.py URL TOKENS PROMPT [TEMPERATURE] [SEED]

Rates are counted from tokens the client actually received over its own wall
clock, because that is the quantity a person experiences. The trace says what
the ring did internally; the two are kept separate so they can disagree.

Streamed, so the first token can be timed rather than only the last. The first
token of a split model carries prefill across every node in the ring; the rest
are decode. Reporting one number for both hides the cost a person notices.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream import complete, options  # noqa: E402

url, tokens, prompt = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if prompt.startswith("@"):  # a prompt in a file: a rendered chat template has newlines
    prompt = open(prompt[1:]).read()
temperature = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7

print(json.dumps(complete(url, prompt, options(tokens, temperature, seed), int(os.environ.get("RUN_CAP_S") or 600))))
