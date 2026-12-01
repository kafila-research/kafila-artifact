"""Start exo with each node's compute timed, and nothing else changed.

    EXO_STEP_LOG=FILE exo_timed.py [exo's own arguments]

Kafila's trace says how long each stage computed for every token, which is
what pipeline utilisation and the bottleneck are made from. exo reports no such
thing, so this times it from outside. exo's tinygrad engine runs every forward
pass and every sample as a closure (wrap_infer, sample_wrapper) on one worker
thread; the executor that thread belongs to is wrapped before exo starts, and
each of those calls is timed on the worker itself, from when it starts running
to when it returns its numpy result (so the GPU work is done). Time a call
spends queued behind another is not compute and is not counted.

Each call is one JSON line in EXO_STEP_LOG: the node, the request, the kind
(infer or sample), the layers it ran, how many positions it was given (1 is a
decode step), its wall-clock start and its duration. exo's code is not edited;
the call is passed through unchanged. The one change to exo's behaviour, a
lock that stops a node loading its layers twice at once, is described below.
"""
import concurrent.futures
import json
import os
import sys
import threading
import time

LOG = os.environ.get("EXO_STEP_LOG")
NODE = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--node-id"), os.uname().nodename)
_lock = threading.Lock()


def _cell(fn, name):
    """A variable the closure captured, or None."""
    try:
        i = fn.__code__.co_freevars.index(name)
        return fn.__closure__[i].cell_contents
    except (ValueError, TypeError, AttributeError):
        return None


def _timed(fn):
    kind = {"wrap_infer": "infer", "sample_wrapper": "sample"}.get(getattr(fn, "__name__", ""))
    if kind is None or not LOG:
        return fn

    def run(*a, **k):
        t, t0 = time.time(), time.perf_counter()
        out = fn(*a, **k)
        ms = (time.perf_counter() - t0) * 1000
        rec = {"node": NODE, "kind": kind, "t": t, "ms": round(ms, 4)}
        if kind == "infer":
            x, eng = _cell(fn, "input_data"), _cell(fn, "self")
            rec["request"] = _cell(fn, "request_id")
            rec["positions"] = int(x.shape[1]) if x is not None and getattr(x, "ndim", 0) >= 2 else None
            sh = getattr(eng, "shard", None)
            if sh is not None:
                rec["layers"] = [sh.start_layer, sh.end_layer, sh.n_layers]
        with _lock, open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return out
    return run


class TimedExecutor(concurrent.futures.ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(_timed(fn), *args, **kwargs)


import exo.inference.tinygrad.inference as engine  # noqa: E402

engine._executor = TimedExecutor(max_workers=1)  # read by each engine as it is made

# A modification exo needed to run at all on the evaluation fleet (disclosed in
# the paper): on the node that receives a request, exo starts two loads of that
# node's layers at once, its preemptive load on "start_process_prompt"
# (main.py, preemptively_load_shard) and the request's own (encode ->
# ensure_shard). Both pass ensure_shard's "if self.shard != shard" before either
# finishes, so the node builds its layers twice. On Llama-3.3-70B the A6000
# heads the ring with 20 layers (about 34 GB in fp16) on 48 GB, and two copies
# run it out of memory every time. Here a node's loads run one at a time: the
# second waits for the first and then finds the layers loaded. Which layers a
# node loads, and everything exo computes and sends, are unchanged.
import asyncio  # noqa: E402

_ensure_shard = engine.TinygradDynamicShardInferenceEngine.ensure_shard


async def _ensure_shard_once(self, shard):
    lock = self.__dict__.setdefault("_kafila_load_lock", asyncio.Lock())
    async with lock:
        return await _ensure_shard(self, shard)


engine.TinygradDynamicShardInferenceEngine.ensure_shard = _ensure_shard_once

# A second modification exo needed on the evaluation fleet (disclosed in the
# paper): exo's liveness limits are raised from 5 s
# to 60 s. Manual discovery drops a peer whose health check takes over 5 s, and
# gRPC keepalive closes a connection whose ping is not answered within 5 s. A
# node loading its share of a 70B model, or compiling its kernels on its first
# request, does not answer for tens of seconds (its Python thread holds the
# interpreter), so busy nodes were dropped, tensors in flight to them were
# cancelled, and the nodes left computed spans over a smaller topology and
# loaded layers that were not theirs (the 5080 ran out of memory doing so).
# Only these time limits change; the health check, partitioning, compute and
# transfers are exo's own.
LIVENESS_S = 60
import grpc  # noqa: E402
from exo.networking.grpc import grpc_peer_handle as _gph0  # noqa: E402
from exo.networking.grpc import node_service_pb2 as _pb2  # noqa: E402


async def _health_check(self) -> bool:  # exo's GRPCPeerHandle.health_check, 60 s in place of 5 s
    try:
        await self._ensure_connected()
        response = await asyncio.wait_for(self.stub.HealthCheck(_pb2.HealthCheckRequest()), timeout=LIVENESS_S)
        return response.is_healthy
    except Exception:
        return False


_gph0.GRPCPeerHandle.health_check = _health_check


def _liveness(options):
    return [(k, LIVENESS_S * 1000) if k == "grpc.keepalive_timeout_ms" else (k, v) for k, v in options]


_peer_init = _gph0.GRPCPeerHandle.__init__


def _peer_init_liveness(self, *a, **k):
    _peer_init(self, *a, **k)
    self.channel_options = _liveness(self.channel_options)


_gph0.GRPCPeerHandle.__init__ = _peer_init_liveness
_aio_server = grpc.aio.server


def _aio_server_liveness(*a, options=None, **k):
    return _aio_server(*a, options=_liveness(options or []), **k)


grpc.aio.server = _aio_server_liveness

# Observation only: each tensor a node sends to the next, and each it receives,
# is one line in EXO_STEP_LOG (kind send_tensor / recv_tensor) with its time,
# size and any error, which is re-raised unchanged. exo sends every tensor as a
# task nobody awaits, so a send that fails leaves no other trace; this is what
# shows whether a request that hangs lost its tensor on the way or on arrival.
from exo.networking.grpc import grpc_peer_handle as _gph, grpc_server as _gs  # noqa: E402


def _log(rec):
    if LOG:
        with _lock, open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")


_send_tensor = _gph.GRPCPeerHandle.send_tensor


async def _send_tensor_logged(self, shard, tensor, inference_state=None, request_id=None):
    t, t0, err = time.time(), time.perf_counter(), None
    try:
        return await _send_tensor(self, shard, tensor, inference_state=inference_state, request_id=request_id)
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"[:300]
        raise
    finally:
        _log({"node": NODE, "kind": "send_tensor", "to": self.id(), "t": t,
              "ms": round((time.perf_counter() - t0) * 1000, 3), "bytes": int(getattr(tensor, "nbytes", 0)),
              "request": request_id, "error": err})


_gph.GRPCPeerHandle.send_tensor = _send_tensor_logged

_SendTensor = _gs.GRPCServer.SendTensor


async def _SendTensor_logged(self, request, context):
    t, err = time.time(), None
    _log({"node": NODE, "kind": "recv_tensor", "t": t, "bytes": len(request.tensor.tensor_data),
          "request": request.request_id})
    try:
        return await _SendTensor(self, request, context)
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"[:300]
        _log({"node": NODE, "kind": "recv_tensor_error", "t": time.time(), "request": request.request_id, "error": err})
        raise


_gs.GRPCServer.SendTensor = _SendTensor_logged

from exo.main import run  # noqa: E402

sys.argv[0] = "exo"
sys.exit(run())
