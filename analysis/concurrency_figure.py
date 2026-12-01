#!/usr/bin/env python3
"""Figure 3: four-user throughput gain over one user against network overhead,
on the three Qwen3 fleets. Each point is the median gain across a fleet's
models, where a model's gain is its median four-user total over its median
one-user total, taken over the merged cell and its sessions.

    python3 analysis/concurrency_figure.py [concurrency.pdf]
"""
import glob
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "qwen3")
FLEETS = [  # label, overhead on the x axis, range label, (model, folder, k)
    ("LAN", 12, "12%", [("qwen3-8b", "lan", 4)]),
    ("US Central", 50, "38–62%", [("qwen3-8b", "us-central-8b", 5),
                                   ("qwen3-14b", "us-central-14b", 5),
                                   ("qwen3-32b", "us-central-32b", 5)]),
    ("Intercont.", 89, "84–94%", [("qwen3-8b", "intercontinental-8b-14b", 5),
                                   ("qwen3-14b", "intercontinental-8b-14b", 5),
                                   ("qwen3-32b", "intercontinental-32b", 5)]),
]
SERIES = [
    ("planner", "Kafila", "#1a5e9c", "o"),
    ("memory", "Mem-prop. (exo)", "#7a8088", "s"),
    ("even", "Uniform (GPipe)", "#b7bcc2", "^"),
]


def gain(folder, model, alloc, k):
    # The merged cell and each of its sessions, as the published figure used.
    one, four = [], []
    files = glob.glob(os.path.join(DATA, folder, f"{model}_k{k}_{alloc}.json"))
    files += glob.glob(os.path.join(DATA, folder, f"{model}_k{k}_{alloc}_s*.json"))
    for f in files:
        for load in json.load(open(f)).get("loads") or []:
            if load.get("clients_ok"):
                (one if load["concurrency"] == 1 else four).append(load["aggregate_tok_s"])
    if not one or not four:
        return None
    return statistics.median(four) / statistics.median(one)


def fleet_gain(models, alloc):
    gains = [g for g in (gain(f, m, alloc, k) for m, f, k in models) if g]
    return statistics.median(gains)


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(3.45, 2.45))
xs = [x for _, x, _, _ in FLEETS]
for alloc, label, colour, marker in SERIES:
    ys = [fleet_gain(models, alloc) for _, _, _, models in FLEETS]
    print(label, " ".join("%.2f" % y for y in ys))
    main = alloc == "planner"
    ax.plot(xs, ys, color=colour, lw=1.7 if main else 1.1, marker=marker, ms=5 if main else 4,
            mfc=colour, mec=colour, zorder=5 if main else 4, label=label, clip_on=False)
ax.set_xlim(97, 4)
ax.set_ylim(1.7, 4.3)
ax.set_yticks([2, 3, 4])
ax.set_xticks(xs)
ax.set_xticklabels(["%s\n%s" % (r, f) for f, _, r, _ in FLEETS], fontsize=7.5)
ax.set_ylabel("throughput gain, 4 users vs 1", fontsize=8)
ax.set_xlabel("network overhead (share of each token)", fontsize=8, labelpad=3)
ax.tick_params(axis="both", length=2.5, pad=2)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower left", frameon=False, fontsize=7.5, handlelength=1.6,
          borderpad=0.2, labelspacing=0.4, handletextpad=0.5)
fig.tight_layout(pad=0.4)
out = sys.argv[1] if len(sys.argv) > 1 else "concurrency.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("wrote", out)
