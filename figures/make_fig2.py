"""Figure 2 (inter-faction observation bias) as a two-panel vector PDF.
Panel (a): hidden critical items vs between-faction trust, by team size.
Panel (b): the per-step drop, which makes the size-dependent dominant step
visible (n=3 cliff at 2.5->3.0; n=6/10 largest step at 1.0->1.5).

  python make_fig2.py   ->  figures/fig2_threshold.pdf
Data: results/experiment_3/exp3_scenarios_*.json (clique scenarios).
"""
import collections
import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repo root (figures/ is one level below)
DATA_GLOB = os.path.join(ROOT, "results", "experiment_3", "exp3_scenarios_*.json")
OUT = os.path.join(HERE, "fig2_threshold.pdf")

MARKERS = {3: "o", 6: "s", 10: "^"}
LINESTYLES = {3: "-", 6: "--", 10: ":"}


def load():
    buckets = collections.defaultdict(list)
    for f in sorted(glob.glob(DATA_GLOB)):
        d = json.load(open(f))
        for r in d.get("results", []):
            if r.get("scenario_type") != "clique":
                continue
            sp = r.get("scenario_param", {})
            t, n = sp.get("external_trust"), sp.get("n")
            if t is None or n is None:
                continue
            buckets[(n, t)].append(r.get("hidden_critical", 0))
    return buckets


def main():
    buckets = load()
    sizes = sorted({n for (n, _) in buckets})
    trusts = sorted({t for (_, t) in buckets})

    means, errs, ks = {}, {}, {}
    for n in sizes:
        ys, es, kk = [], [], []
        for t in trusts:
            xs = buckets.get((n, t), [])
            if not xs:
                ys.append(np.nan); es.append(0); kk.append(0); continue
            ys.append(statistics.mean(xs))
            es.append(statistics.pstdev(xs) / max(1, len(xs)) ** 0.5 if len(xs) > 1 else 0)
            kk.append(len(xs))
        means[n], errs[n], ks[n] = ys, es, kk

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.4))

    # --- Panel (a): observation-bias curve ---
    for n in sizes:
        axL.errorbar(trusts, means[n], yerr=errs[n], marker=MARKERS.get(n, "o"),
                     linestyle=LINESTYLES.get(n, "-"), linewidth=2.4, markersize=9,
                     capsize=3.0, color="black", label=f"n = {n}  ({sum(ks[n])} teams)")
    axL.set_xlabel("Inter-faction trust level", fontsize=15, fontweight="bold")
    axL.set_ylabel("Hidden critical items\n(mean per team)", fontsize=15, fontweight="bold")
    axL.set_xticks(trusts)
    axL.set_xticklabels([f"{t}" for t in trusts], fontsize=12)
    axL.tick_params(axis="y", labelsize=12)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.yaxis.grid(True, linestyle="--", alpha=0.3, color="gray")
    axL.legend(loc="upper right", frameon=True, fontsize=12)
    axL.set_title("(a) Observation-bias curve", fontsize=14)

    # --- Panel (b): per-step drop (dominant step by size) ---
    step_labels = [f"{trusts[i]}→{trusts[i+1]}" for i in range(len(trusts) - 1)]
    x = np.arange(len(step_labels))
    for n in sizes:
        y = means[n]
        drops = [y[i] - y[i + 1] for i in range(len(y) - 1)]
        axR.plot(x, drops, marker=MARKERS.get(n, "o"), linestyle=LINESTYLES.get(n, "-"),
                 linewidth=2.4, markersize=9, color="black", label=f"n = {n}")
        di = int(np.nanargmax(drops))
        axR.scatter([x[di]], [drops[di]], s=190, facecolors="none",
                    edgecolors="black", linewidths=1.8, zorder=5)
    axR.axhline(0, color="gray", linewidth=0.8)
    axR.set_xlabel("Trust step", fontsize=15, fontweight="bold")
    axR.set_ylabel("Drop in hidden items\n(per step)", fontsize=15, fontweight="bold")
    axR.set_xticks(x)
    axR.set_xticklabels(step_labels, fontsize=10, rotation=45, ha="right")
    axR.tick_params(axis="y", labelsize=12)
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.yaxis.grid(True, linestyle="--", alpha=0.3, color="gray")
    axR.legend(loc="upper right", frameon=True, fontsize=12)
    axR.set_title("(b) Dominant step by team size (circled)", fontsize=14)

    plt.tight_layout()
    plt.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
