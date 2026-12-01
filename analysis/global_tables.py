#!/usr/bin/env python3
"""Tables 5 and 6: Llama-3.3-70B on the Global fleet.

Every figure comes from a session's load tests: one user is the one-client test
(its throughput and its time to first token) and four users is the total
throughput of the four-client test. Each cell is the median over the sessions
that ran the test, with the range across them in brackets. exo session 1 ran
no load tests, so exo's figures cover sessions 2 to 5.

    python3 analysis/global_tables.py
"""
import glob
import json
import os
import re
import statistics

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "global")
MODEL = "llama-3.3-70b_k7"


def sessions(system, cell):
    pattern = os.path.join(DATA, system, f"{MODEL}_{cell}_s*.json")
    files = [f for f in glob.glob(pattern) if re.search(r"_s\d+\.json$", f)]
    out = []
    for f in sorted(files):
        loads = {l["concurrency"]: l for l in json.load(open(f)).get("loads") or [] if l.get("clients_ok")}
        if 1 in loads and 4 in loads:
            out.append((rate(loads[1]), loads[1]["ttft_median_s"], rate(loads[4])))
    return out


def rate(load):
    """Total tokens over wall time. The recorded aggregate is rounded to two
    places, which hides exo's rates; Kafila's and Petals' agree with it."""
    if load.get("tokens_total") is not None and load.get("wall_s"):
        return load["tokens_total"] / load["wall_s"]
    return load["aggregate_tok_s"]


def cell(values, fmt):
    m = statistics.median(values)
    if len(values) == 1:
        return fmt % m
    return (fmt + " (" + fmt + "-" + fmt + ")") % (m, min(values), max(values))


def row(label, system, cell_name, fmt="%.2f"):
    s = sessions(system, cell_name)
    if not s:
        merged = json.load(open(os.path.join(DATA, system, f"{MODEL}_{cell_name}.json")))
        why = merged.get("why", "").removeprefix("Error: session: ")
        print(f"{label:34s} {'no load test' if merged.get('formed') else 'refused: ' + why}")
        return
    one, ttft, four = zip(*s)
    print(f"{label:34s} {cell(one, fmt):22s} {cell(ttft, '%.1f'):22s} {cell(four, fmt):22s} n={len(s)}")


print("Table 5. Llama-3.3-70B on the Global fleet")
print(f"{'System':34s} {'1 user, tok/s':22s} {'First token, s':22s} {'4 users, tok/s':22s}")
row("Kafila", "kafila", "planner")
row("Petals, private swarm", "petals", "petals")
row("exo", "exo", "exo", "%.3f")
print("Kafila without speculation, one session each")
row("  Planner", "kafila-nodraft", "planner")
row("  Memory-proportional", "kafila-nodraft", "memory")
row("  Uniform", "kafila-nodraft", "even")
row("  Bandwidth-proportional", "kafila-nodraft", "bandwidth")
row("  Single machine", "kafila-nodraft", "single")
print()
print("Table 6. One planner decision varied at a time, with speculative decoding")
row("Kafila (full planner)", "kafila", "planner")
row("Order by relay count", "kafila", "counted")
row("Head pinned at opener", "kafila", "pinned")
row("Every member kept", "kafila", "all")
