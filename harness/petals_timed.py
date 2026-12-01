"""Start a Petals server with its compute timed, and nothing else changed.

    PETALS_STEP_LOG=FILE PETALS_NODE=NAME petals_timed.py [run_server's own arguments]

Kafila's trace says how long each stage computed for every token, which is
what pipeline utilisation and the bottleneck are made from. Petals reports no
such thing, so this times it from outside. A server runs its whole span of
blocks for one inference step in one call, _MergedInferenceStep.__call__; that
call is wrapped before the server starts, and timed from entry until the
device has finished its work (a synchronize, which the step's output needs
before it is sent anyway).

Each step is one JSON line in PETALS_STEP_LOG: the node, the blocks it ran,
how many positions and sequences it was given (1 position is a decode step),
its wall-clock start and its duration. Petals' code is not edited; the call is
passed through unchanged.
"""
import json
import os
import runpy
import sys
import threading
import time

import torch

from petals.server import backend

LOG = os.environ.get("PETALS_STEP_LOG")
NODE = os.environ.get("PETALS_NODE") or os.uname().nodename
_lock = threading.Lock()
_call = backend._MergedInferenceStep.__call__


def _sync(t):
    if t.is_cuda:
        torch.cuda.synchronize(t.device)
    elif t.device.type == "mps":
        torch.mps.synchronize()


def timed(self, hidden_states, hypo_ids, inference_infos, *prompts):
    t, t0 = time.time(), time.perf_counter()
    out = _call(self, hidden_states, hypo_ids, inference_infos, *prompts)
    _sync(out[0])
    ms = (time.perf_counter() - t0) * 1000
    if LOG:
        uids = [str(i.uid) for i in inference_infos]
        rec = {"node": NODE, "kind": "infer", "t": t, "ms": round(ms, 4),
               "positions": int(hidden_states.shape[1]), "batch": int(hidden_states.shape[0]),
               "blocks": [uids[0], uids[-1]] if uids else None}
        with _lock, open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return out


backend._MergedInferenceStep.__call__ = timed
sys.argv[0] = "petals.cli.run_server"
runpy.run_module("petals.cli.run_server", run_name="__main__", alter_sys=True)
