"""
Figure 1 for the BRM manuscript: a conceptual overview of the consensus-cost
instrument, in three bands (input -> instrument -> validation), echoing the
CogSci protocol figure's structure.

The toy transcript is built so a correct dissenter (who raises the odd-number
card the Wason rule also needs) is talked out of it, so the figure shows the
suppression event the paper measures.

  python scripts/analysis/make_fig_overview.py
writes docs/brm_submission/fig_overview.pdf and .png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs", "brm_submission")

INK = "#1a1a1a"
MUTE = "#5b5b5b"
BAND_IN = "#eaf1f8"   # input band fill
BAND_INST = "#f1f0ec"  # instrument band fill
BAND_VAL = "#eaf3ec"  # validation band fill
EDGE = "#9aa0a6"
ACCENT = "#b23b3b"     # the suppression highlight


def box(ax, x, y, w, h, fc, ec=EDGE, lw=1.0, r=2.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))


def text(ax, x, y, s, size=8.5, ha="center", va="center", color=INK,
         weight="normal", family="sans-serif", style="normal"):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color,
            weight=weight, family=family, style=style, zorder=4)


def arrow(ax, x0, y0, x1, y1, color=MUTE, lw=1.6):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
        color=color, lw=lw, zorder=3, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(8.4, 7.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---- band backgrounds ----
    box(ax, 1, 70.5, 98, 28, BAND_IN, ec="#c9d6e5", lw=1.0, r=2.5)
    box(ax, 1, 35.5, 98, 31, BAND_INST, ec="#d8d5cc", lw=1.0, r=2.5)
    box(ax, 1, 2.0, 98, 30, BAND_VAL, ec="#cbe0cf", lw=1.0, r=2.5)

    # ================= BAND 1 : INPUT =================
    text(ax, 4, 94.5, "1", size=14, ha="left", weight="bold", color="#33618f")
    text(ax, 9, 94.5,
         "Input: one real group deliberation, with the outcome withheld",
         size=11, ha="left", weight="bold", color="#33618f")

    # transcript card (monospace)
    box(ax, 5, 72.5, 56, 19.5, "white", ec="#c9d6e5", lw=1.0, r=1.8)
    tr = ("P1:  rule is 'vowel -> even', so flip  A  and  4 .\n"
          "P2:  agreed, A and 4.\n"
          "P3:  but the 7 could break the rule too, no?\n"
          "P1:  no need. it's just A and 4.\n"
          "P3:  ...ok, A and 4 then.")
    text(ax, 7.5, 82.2, tr, size=8.0, ha="left", va="center",
         family="monospace", color=INK)
    # highlight the suppressed correct dissenter
    text(ax, 7.5, 74.4,
         "P3 raises the card the rule also needs, then is talked out of it",
         size=7.6, ha="left", va="center", style="italic", color=ACCENT)

    # withheld-outcome chip
    box(ax, 64, 78.5, 31, 10, "white", ec="#c9d6e5", lw=1.0, r=1.8)
    text(ax, 79.5, 84.3, "final decision quality", size=8.2, color=MUTE)
    text(ax, 79.5, 81.0, "WITHHELD from the rater", size=9.0, weight="bold",
         color=ACCENT)

    arrow(ax, 50, 70.3, 50, 66.8, color="#7d8b99")

    # ================= BAND 2 : INSTRUMENT =================
    text(ax, 4, 62.5, "2", size=14, ha="left", weight="bold", color="#7a6f57")
    text(ax, 9, 62.5,
         "Outcome-blind LLM rater  →  seven-field consensus-cost signature",
         size=11, ha="left", weight="bold", color="#7a6f57")

    # rater box
    box(ax, 5, 38.0, 33, 19.5, "white", ec="#d8d5cc", lw=1.0, r=1.8)
    text(ax, 21.5, 54.3, "LLM reads the transcript only", size=8.8,
         weight="bold", color=INK)
    text(ax, 21.5, 47.6,
         "marks every moment a doubt\nis raised, and how it ends:\n"
         "integrated  /  suppressed  /\nsteamrolled",
         size=8.2, color=INK)

    arrow(ax, 38.3, 47.7, 43.5, 47.7, color="#9a8f77")

    # signature box (two groups)
    box(ax, 44, 38.0, 51, 19.5, "white", ec="#d8d5cc", lw=1.0, r=1.8)
    # voicing facet
    box(ax, 46, 46.5, 21, 9.0, "#f4f1e8", ec="#d8d5cc", lw=0.8, r=1.4)
    text(ax, 56.5, 53.4, "voicing facet", size=7.8, weight="bold", color=MUTE)
    text(ax, 56.5, 49.8, "dissent surfaced", size=8.2, color=INK)
    # cost composite
    box(ax, 69, 39.5, 24, 16.0, "#f4ece9", ec="#e0cdc7", lw=0.8, r=1.4)
    text(ax, 81, 53.4, "six-item cost composite", size=7.8, weight="bold",
         color="#8a4a3f")
    text(ax, 81, 46.7,
         "dissent integrated\nsuppression\nfake consensus\n"
         "confident-wrong dominance\npremature closure\nconsensus cost",
         size=7.6, color=INK)
    text(ax, 56.5, 41.6, "high score =\nlower-cost, genuine\nagreement",
         size=7.5, ha="center", color=MUTE)

    arrow(ax, 50, 35.3, 50, 31.8, color="#6f9277")

    # ================= BAND 3 : VALIDATION =================
    text(ax, 4, 28.7, "3", size=14, ha="left", weight="bold", color="#3f7a4f")
    text(ax, 9, 28.7,
         "Validated against an objective criterion (500 real groups, DeliData)",
         size=11, ha="left", weight="bold", color="#3f7a4f")

    cards = [
        ("Predicts decision quality", "even after prior\ncompetence is removed"),
        ("Agrees with human coders", "on the concrete,\nobservable fields"),
        ("Linked to suppression", "a correct member\ntalked out of it"),
        ("Robust", "across prompt, model,\ngroup size, unseen tasks"),
    ]
    x0, w, gap = 5, 21.8, 2.0
    for i, (head, sub) in enumerate(cards):
        x = x0 + i * (w + gap)
        box(ax, x, 4.5, w, 18.5, "white", ec="#cbe0cf", lw=1.0, r=1.6)
        text(ax, x + w / 2, 18.0, head, size=8.5, weight="bold", color="#2f6b3f")
        text(ax, x + w / 2, 11.5, sub, size=8.0, color=INK)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_overview.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.05)
    print("wrote", os.path.join(OUT, "fig_overview.pdf"))


if __name__ == "__main__":
    main()
