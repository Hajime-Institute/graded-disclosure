"""
Figure: mechanistic-twin observation-bias curves (Exp. 2), continuous vs.
categorical perception, for the 6-person (3v3) team. Shows that the sharp
T~3 threshold is generated only when the Eq.1 perception step is binary.

Output: JASSS/figures/mechanistic_twin_threshold.png
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_mechanistic_twin import experiment2, DEFAULTS, SEED  # noqa: E402

SIZE = 6


def curve_for(variant, P):
    rng = np.random.default_rng(SEED)
    curve, tls = experiment2(variant, rng, P)
    return np.array(tls), np.array([curve[SIZE][t] for t in tls])


def main():
    P = dict(DEFAULTS)
    t, y_cont = curve_for("continuous", P)
    _, y_cat = curve_for("categorical", P)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(t, y_cont, "o--", color="#888888", lw=2, ms=6,
            label="continuous cost only (Eq. 2)")
    ax.plot(t, y_cat, "s-", color="#1f4e79", lw=2.4, ms=6,
            label="categorical perception (Eq. 1 + Eq. 2)")

    # shade the empirically-reported threshold zone (LLM: 3.0 -> 3.5)
    ax.axvspan(3.0, 3.5, color="#f0c419", alpha=0.25,
               label="LLM empirical threshold zone")

    ax.set_xlabel("inter-faction trust $t$")
    ax.set_ylabel("mean hidden critical items (6-person team)")
    ax.set_title("Mechanistic twin: only categorical perception\n"
                 "reproduces the sharp threshold", fontsize=11)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out_dir = os.path.normpath(os.path.join(HERE, "..", "..", "JASSS", "figures"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "mechanistic_twin_threshold.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
