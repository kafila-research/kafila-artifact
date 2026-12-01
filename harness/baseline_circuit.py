"""What one token cost a baseline, in the shape Kafila's circuit summary has.

    baseline_circuit.py exo|petals SESSION.json STEPLOG [STEPLOG ...]

The step logs are what exo_timed.py or petals_timed.py wrote on each node: one
line per forward pass (and, for exo, per sample), timed on the node. The
session's JSON is what the sweep recorded from the client. Out comes the same
fields research/gpu/circuit gives Kafila, defined the same way
(x/cluster/trace/summary.go, DecodeCircuit):

  stages         each node's compute for one decode step, the median over every
                 decode step of the session, with its 10th and 90th percentiles
  compute_ms     the stages' medians added up
  bottleneck_ms  the largest of them, and bottleneck_node the stage it was
  circuit_ms     one token's whole time: the median decode step as the clients
                 saw it, over every request of the session (Kafila's is the head's round trip, which includes the
                 same work and the same network)
  in_flight_ms   circuit_ms less compute_ms, floored at 0: the network, and any
                 time a system spends that is neither

A decode step is a forward pass given one position. For exo, the last node's
sample is part of its stage, as Kafila's head samples within its own. For
Petals, the client's embeddings, final norm and output layer (timed by
petals_ask.py) are a stage of their own, since the client runs them for every
token between the servers' steps.
"""
import json
import sys


def q(v, p):
    """As summary.go's quantile: the sorted values at index p * (n - 1), truncated."""
    if not v:
        return 0.0
    c = sorted(v)
    return c[int(p * (len(c) - 1))]


def med(v):
    return q(v, 0.5)


def stage(name, ms):
    return {"node": name, "compute_ms": med(ms), "p10_ms": q(ms, 0.1), "p90_ms": q(ms, 0.9), "tokens": len(ms)}


def main():
    system, session_path, logs = sys.argv[1], sys.argv[2], sys.argv[3:]
    session = json.load(open(session_path)) if session_path != "-" else {}
    recs = []
    for path in logs:
        try:
            for line in open(path):
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        except (OSError, ValueError):
            continue

    by_node, samples, order = {}, {}, {}
    for r in recs:
        if r.get("kind") == "sample":
            samples.setdefault(r["node"], []).append(r["ms"])
        elif r.get("kind") == "infer" and r.get("positions") == 1:
            by_node.setdefault(r["node"], []).append(r["ms"])
            # Ordered along the ring by the first layer each node holds.
            if system == "exo" and r.get("layers"):
                order[r["node"]] = (r["layers"][0], f"{r['node']} [{r['layers'][0]},{r['layers'][1] + 1})")
            elif system == "petals" and r.get("blocks"):
                first = int(str(r["blocks"][0]).rsplit(".", 1)[-1])
                last = int(str(r["blocks"][1]).rsplit(".", 1)[-1])
                order[r["node"]] = (first, f"{r['node']} [{first},{last + 1})")

    stages = []
    for node in sorted(by_node, key=lambda n: order.get(n, (0, n))[0]):
        ms = by_node[node]
        if system == "exo" and samples.get(node):
            # The node that samples does so once per decode step; its stage is
            # its forward pass and its sample, the medians added.
            s = stage(order.get(node, (0, node))[1], ms)
            sm = med(samples[node])
            for key in ("compute_ms", "p10_ms", "p90_ms"):
                s[key] += sm
            s["sample_ms"] = sm
            stages.append(s)
        else:
            stages.append(stage(order.get(node, (0, node))[1], ms))

    runs = [r for r in session.get("runs") or [] if r.get("tokens")]
    # Every request of the session, the loads' clients with the runs, as the
    # stages' times pool every decode step and Kafila's circuit pools every hop.
    every = runs + [c for l in session.get("loads") or [] for c in l.get("per_client") or [] if c.get("tokens")]
    if system == "petals":
        client = [x for r in every for x in r.get("client_compute_ms") or []]
        if client:
            stages.insert(0, stage("client (embeddings, norm, output layer)", client))
        steps = [x for r in every for x in r.get("decode_steps_ms") or []]
        circuit = med(steps) if steps else None
    else:
        # exo streams a token per step; a request's decode rate is the inverse
        # of its step time.
        per = [1000.0 / r["decode_tok_s"] for r in every if r.get("decode_tok_s")]
        circuit = med(per) if per else None

    if not stages:
        print("{}")
        return
    compute = sum(s["compute_ms"] for s in stages)
    b = max(stages, key=lambda s: s["compute_ms"])
    ttfts = [r["ttft_s"] * 1000 for r in runs if r.get("ttft_s") is not None]
    out = {
        "source": f"{system} step timing ({'exo_timed.py' if system == 'exo' else 'petals_timed.py, petals_ask.py'})",
        "hops": min(s["tokens"] for s in stages),
        "requests": len(runs),
        "circuit_ms": circuit,
        "compute_ms": compute,
        "in_flight_ms": max(0.0, circuit - compute) if circuit else None,
        "bottleneck_node": b["node"],
        "bottleneck_ms": b["compute_ms"],
        "per_user_tok_s": 1000.0 / circuit if circuit else None,
        "ceiling_tok_s": 1000.0 / b["compute_ms"] if b["compute_ms"] else None,
        "stages": stages,
        # The client's first token, as the session recorded it; there is no
        # per-request server trace to take it from as Kafila's has.
        "ttft_ms": med(ttfts) if ttfts else None,
        "ttft_unsound": 0,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
