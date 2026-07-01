"""Figure 3 (mechanistic twin, 6-person team) as a vector PDF with large fonts.

Continuous cost alone gives a smooth decline; the categorical perception step
concentrates the drop in a single step (at 2.5 -> 3.0, the perceptual boundary).
Curves are the verified twin outputs from results/mechanistic_twin/main_run.txt
(deterministic, seed=42). The old yellow "3.0-3.5 threshold zone" shading is
dropped for consistency with the corrected text.

  python make_fig3.py   ->  figures/fig3_twin.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig3_twin.pdf")

# 6-person team, hidden critical items vs inter-faction trust (main_run.txt)
T = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
CONT = [20.8, 19.7, 17.5, 16.1, 13.6, 12.9, 11.2, 9.4, 8.0]
CAT = [20.8, 19.7, 17.5, 16.1, 7.0, 8.4, 7.9, 7.9, 8.0]


def main():
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(T, CONT, "o--", color="#8a8a8a", lw=2.6, ms=10,
            label="continuous cost only (Eq. 2)")
    ax.plot(T, CAT, "s-", color="#1f4e79", lw=3.0, ms=10,
            label="categorical perception (Eq. 1 + Eq. 2)")

    ax.set_xlabel("Inter-faction trust", fontsize=17, fontweight="bold")
    ax.set_ylabel("Hidden critical items\n(6-person team)", fontsize=17, fontweight="bold")
    ax.set_xticks(T)
    ax.set_xticklabels([f"{t}" for t in T], fontsize=14)
    ax.tick_params(axis="y", labelsize=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3, color="gray")
    ax.legend(frameon=False, fontsize=14, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
