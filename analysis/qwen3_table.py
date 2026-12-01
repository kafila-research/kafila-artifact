#!/usr/bin/env python3
"""Table 2: Kafila against uniform and memory-proportional division on the
three Qwen3 fleets, without speculative decoding.

Imbalance is the slowest stage's compute over the fastest's. Bottleneck is the
slowest stage per token. Balance is mean stage compute over the bottleneck.
Throughput is the median over five sessions, with half the range across them.

    python3 analysis/qwen3_table.py [out.tex]
"""
import json
import os
import sys

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "qwen3")
FLEETS = [
    ("LAN", "12\\% network overhead",
     [("Qwen3-8b", "lan", "qwen3-8b", 4)]),
    ("US Central", "38 to 62\\% network overhead",
     [("Qwen3-8b", "us-central-8b", "qwen3-8b", 5),
      ("Qwen3-14b", "us-central-14b", "qwen3-14b", 5),
      ("Qwen3-32b", "us-central-32b", "qwen3-32b", 5)]),
    ("Intercontinental", "84 to 94\\% network overhead",
     [("Qwen3-8b", "intercontinental-8b-14b", "qwen3-8b", 5),
      ("Qwen3-14b", "intercontinental-8b-14b", "qwen3-14b", 5),
      ("Qwen3-32b", "intercontinental-32b", "qwen3-32b", 5)]),
]
ORDER = ["planner", "memory", "even"]
LABEL = {"planner": "Kafila", "memory": "Mem-prop.\\,(exo)", "even": "Uniform\\,(GPipe)"}


def load(folder, model, alloc, k):
    path = os.path.join(DATA, folder, f"{model}_k{k}_{alloc}.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    if not d.get("formed"):
        return {"infeasible": True}
    c = d["circuit"]
    compute = [s["compute_ms"] for s in c["stages"]]
    spread = (d.get("spread") or {}).get("tok_s_median") or {}
    tok = d["tok_s_median"]
    return {
        "imb": max(compute) / min(compute),
        "bott": c["bottleneck_ms"],
        "bal": 100 * c["compute_ms"] / (len(compute) * c["bottleneck_ms"]),
        "tok": tok,
        "half": (spread.get("max", tok) - spread.get("min", tok)) / 2,
    }


def rows():
    out = []
    for fleet, overhead, models in FLEETS:
        out.append(r"\midrule")
        out.append(r"\multicolumn{6}{@{}l}{\textbf{%s}, %s}\\[1pt]" % (fleet, overhead))
        for i, (label, folder, model, k) in enumerate(models):
            if i:
                out.append(r"\cmidrule(l{2pt}){2-6}")
            cells = {a: load(folder, model, a, k) for a in ORDER}
            ok = {a: v for a, v in cells.items() if v and not v.get("infeasible")}
            best = {
                "imb": min(ok, key=lambda a: ok[a]["imb"]),
                "bott": min(ok, key=lambda a: ok[a]["bott"]),
                "bal": max(ok, key=lambda a: ok[a]["bal"]),
                "tok": max(ok, key=lambda a: ok[a]["tok"]),
            }
            for j, a in enumerate(ORDER):
                x = cells[a]
                lead = r"\multirow{3}{*}{%s}" % label if j == 0 else ""
                if x is None:
                    continue
                if x.get("infeasible"):
                    out.append(r"%s & %s & \multicolumn{4}{c}{\textit{infeasible}}\\" % (lead, LABEL[a]))
                    continue

                def bold(key, text):
                    return r"\textbf{%s}" % text if best[key] == a else text

                tok = bold("tok", "%.1f" % x["tok"])
                if x["half"] > 0.05:
                    tok += r"\,{\scriptsize$\pm$%.1f}" % x["half"]
                out.append(r"%s & %s & %s & %s & %s & %s\\" % (
                    lead, LABEL[a], bold("imb", "%.2f" % x["imb"]), bold("bott", "%.1f" % x["bott"]),
                    bold("bal", r"%.0f\%%" % x["bal"]), tok))
    return out


TEX = r"""\begin{table}[t]
\caption{Kafila against baselines, best bold}
\label{tab:results}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l l r r r r@{}}
\toprule
Model & Allocation & Imbal. & Bneck & Bal. & tok/s \\
      &            & \scriptsize max/min & \scriptsize ms & & \\
%s
\bottomrule
\end{tabular}
\end{table}
"""

if __name__ == "__main__":
    tex = TEX % "\n".join(rows())
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(tex)
    print(tex)
