#!/usr/bin/env python3
"""Merge several independent sessions of one cell into a single result.

A cell used to be one session, and a session draws its network once. The edges
are punched when the ring forms and then kept for the life of that session, so
the five repeats inside it re-time the same set of links and report only how
much decode varies. On the five-machine US fleet that hid the thing that
actually moved the answer: the same allocation, on the same machines, with the
same division of blocks, measured 40.4 ms of in-flight time in one session and
71.5 ms in the next, and its throughput went from 15.19 to 8.97 tokens a second.
Compute over the same pair of runs moved by under 3 per cent.

With one session per allocation there is no way to tell that apart from an
allocation being better. Ranking five allocations on one draw each produced two
orderings from two runs that agreed on nothing.

So a cell is now several sessions, and this merges them. Numbers that vary are
reported as a median over sessions with the spread beside them, and the
structure that does not vary -- which member held which blocks, how the ring was
ordered, which edges went direct -- is taken from the session whose throughput
was the median, and checked across the rest.

The merged file keeps the single-session field names at the top level so the
table and figure generators read it unchanged. What is new is `sessions`, the
full per-session records, and `spread`, which is what makes a claim about one
allocation beating another checkable.
"""

import json
import statistics
import sys
from pathlib import Path


def median(xs):
    return statistics.median(xs) if xs else None


def spread_of(xs):
    """Enough to see whether a difference between allocations means anything."""
    if not xs:
        return None
    lo, hi, mid = min(xs), max(xs), statistics.median(xs)
    return {
        "n": len(xs),
        "min": lo,
        "max": hi,
        "median": mid,
        # Relative, because the interesting question is always "is the gap
        # between two allocations bigger than the gap within one of them".
        "rel_range": (hi - lo) / mid if mid else None,
        "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0,
    }


# Numbers worth carrying a spread. Everything else is structure or a label.
CIRCUIT_KEYS = [
    "bottleneck_ms", "compute_ms", "in_flight_ms", "circuit_ms",
    "per_user_tok_s", "ceiling_tok_s", "ttft_ms", "ttft_prefill_ms",
    "ttft_decode_ms", "hops", "hop_bytes", "requests",
]


def main():
    dest, out_dir, cell, sessions = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])

    records = []
    for i in range(1, sessions + 1):
        p = out_dir / f"{cell}_s{i}.json"
        if p.is_file() and p.stat().st_size:
            try:
                r = json.loads(p.read_text())
                r["_session"] = i
                records.append(r)
            except json.JSONDecodeError:
                pass

    if not records:
        json.dump({"cell": cell, "formed": False, "why": "no session produced a result",
                   "sessions_attempted": sessions}, open(dest, "w"), indent=1)
        return 0

    formed = [r for r in records if r.get("formed")]
    if not formed:
        # Every session failed. Keep them all: which of them failed differently
        # is the only diagnostic there is.
        json.dump({"cell": cell, "formed": False,
                   "why": records[0].get("why", "no session formed a ring"),
                   "sessions_attempted": sessions, "sessions": records},
                  open(dest, "w"), indent=1)
        return 0

    toks = [r["tok_s_median"] for r in formed if r.get("tok_s_median") is not None]
    # The representative session is the one at the median throughput, so the
    # structure reported beside the medians is a division that really ran rather
    # than an average of divisions, which would describe no session at all.
    rep = formed[0]
    if toks:
        target = statistics.median_low(toks)
        rep = next(r for r in formed if r.get("tok_s_median") == target)

    merged = dict(rep)
    merged.pop("_session", None)
    merged["cell"] = cell
    merged["sessions_formed"] = len(formed)
    merged["sessions_attempted"] = sessions
    merged["representative_session"] = rep.get("_session")

    sp = {}
    if toks:
        merged["tok_s_median"] = median(toks)
        sp["tok_s_median"] = spread_of(toks)

    ready = [r["ready_s"] for r in formed if isinstance(r.get("ready_s"), (int, float))]
    if ready:
        merged["ready_s"] = median(ready)
        sp["ready_s"] = spread_of(ready)

    circuits = [r.get("circuit") or {} for r in formed]
    if any(circuits):
        merged_circuit = dict(rep.get("circuit") or {})
        for key in CIRCUIT_KEYS:
            vals = [c[key] for c in circuits if isinstance(c.get(key), (int, float))]
            if vals:
                merged_circuit[key] = median(vals)
                sp[f"circuit.{key}"] = spread_of(vals)
        merged["circuit"] = merged_circuit

    # Aggregate throughput is matched by client count, not by position: a
    # session that failed one load level must not shift another's numbers.
    by_conc = {}
    for r in formed:
        for load in r.get("loads") or []:
            c = load.get("concurrency")
            v = load.get("aggregate_tok_s")
            if c is not None and isinstance(v, (int, float)):
                by_conc.setdefault(c, []).append(v)
    if by_conc:
        loads = []
        for load in rep.get("loads") or []:
            c = load.get("concurrency")
            merged_load = dict(load)
            if c in by_conc:
                merged_load["aggregate_tok_s"] = median(by_conc[c])
                sp[f"aggregate_tok_s@{c}"] = spread_of(by_conc[c])
            loads.append(merged_load)
        merged["loads"] = loads

    # Whether the planner made the same decision every time. If it did not, a
    # median over sessions is averaging two different plans and the reader has
    # to be told.
    orders = {json.dumps((r.get("ordering") or {}).get("relayed_edges")) for r in formed}
    divisions = {json.dumps([s.get("blocks") for s in (r.get("stages") or [])]) for r in formed}
    merged["stable_across_sessions"] = {
        "division": len(divisions) == 1,
        "relayed_edges": len(orders) == 1,
        "divisions_seen": len(divisions),
    }

    merged["spread"] = sp
    merged["sessions"] = records

    json.dump(merged, open(dest, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
