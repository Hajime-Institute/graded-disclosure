"""Research-design schematic: 3-layer validation of the LLM-sim psych-safety
instrument (consensus-formation cost). Output: docs/figures/design_3layer.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.4, color=color))


def main():
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(6, 10.6, "LLM-simulation as a psychological-safety INSTRUMENT — 3-layer validation",
            ha="center", fontsize=13, weight="bold")
    ax.text(6, 10.15, "Seed sim from a team survey → read out 'consensus-formation cost' "
            "(effort + genuine integration vs suppressed/fake consensus)",
            ha="center", fontsize=9, style="italic", color="#555")

    blue, green, amber, gray, red = "#cfe2f3", "#d9ead3", "#fff2cc", "#eeeeee", "#f4cccc"

    # Instrument (center top)
    box(ax, 4.3, 8.6, 3.4, 0.95,
        "THE INSTRUMENT\nteam survey → LLM multi-agent sim →\nconsensus-formation-cost metric", "#d0e0e3", fs=9)

    # Layer 1 — calibration (left)
    ax.text(2.0, 7.9, "LAYER 1 — calibration", ha="center", fontsize=10, weight="bold", color="#1f4e79")
    box(ax, 0.3, 6.4, 3.4, 1.2,
        "Synthesize teams from\nEdmondson(1999)+Frazier(2017)\nverified covariance\n(PS 5.25/1.03, α.82; ρ̂ matrix)", blue)
    box(ax, 0.3, 4.9, 3.4, 1.0,
        "Seed sim → consensus-cost\nCHECK: metric tracks seeded PS\n(circular by design — calibration only)", blue)
    arrow(ax, 2.0, 6.4, 2.0, 5.9)
    ax.text(2.0, 4.6, "✓ built: synthesize_teams.py\n(PS×obs .61/.44, α.80 recovered)",
            ha="center", fontsize=7.5, color="#1f4e79")

    # Layer 2 — held-out outcome (center)
    ax.text(6.0, 7.9, "LAYER 2 — held-out outcome", ha="center", fontsize=10, weight="bold", color="#7f6000")
    box(ax, 4.3, 6.4, 3.4, 1.2,
        "Synthesize from SELF-REPORT only.\nPredict the OBSERVER-rated outcome\n(Edmondson PS×obs-perf .47,\nobs-learning .60) — never seeded", amber)
    box(ax, 4.3, 4.9, 3.4, 1.0,
        "Does consensus-cost predict the\nheld-out observer outcome?\n(semi-independent: breaks self-report loop)", amber)
    arrow(ax, 6.0, 6.4, 6.0, 5.9)

    # Layer 3 — real independent anchor (right)
    ax.text(10.0, 7.9, "LAYER 3 — real anchor (non-circular)", ha="center", fontsize=10, weight="bold", color="#38761d")
    box(ax, 8.3, 6.4, 3.5, 1.2,
        "REAL teams, never synthesized:\nVerwijs&Russo 1,193 Scrum teams\n(Zenodo) — PS + stakeholder-sat,\nquality, release-freq, morale", green)
    box(ax, 8.3, 4.9, 3.5, 1.0,
        "Seed sim from real PS → predict real\noutcomes. INCREMENTAL validity\nover the raw survey? cross-domain?", green)
    arrow(ax, 10.0, 6.4, 10.0, 5.9)
    ax.text(10.0, 4.6, "✓ downloaded & verified:\nreal PS→stakeholder-sat r=.50",
            ha="center", fontsize=7.5, color="#38761d")
    box(ax, 8.3, 3.5, 3.5, 0.8,
        "+ Buvik&Tkalich 43 NO agile teams\n+ DeliData/AMI process sanity", gray, fs=7.5)

    # instrument feeds all three
    arrow(ax, 5.0, 8.6, 2.0, 7.65)
    arrow(ax, 6.0, 8.6, 6.0, 7.65)
    arrow(ax, 7.0, 8.6, 10.0, 7.65)

    # claim box (bottom)
    box(ax, 1.0, 2.0, 10.0, 1.1,
        "CLAIM: a consensus-formation-cost metric read from an LLM sim seeded by a team's self-report survey\n"
        "predicts OBSERVER-rated / real team outcomes — with incremental validity over the survey — and\n"
        "generalizes across independent real datasets. The sim measures what surveys can't: genuine vs fake consensus.",
        "#d0e0e3", fs=9)
    arrow(ax, 2.0, 4.9, 4.0, 3.1)
    arrow(ax, 6.0, 4.9, 6.0, 3.1)
    arrow(ax, 10.0, 4.9, 8.0, 3.1)

    # circularity caution
    box(ax, 1.0, 0.5, 10.0, 1.0,
        "CIRCULARITY GUARD: Layer 1 is calibration only (acknowledged circular). The defensible evidence is\n"
        "Layer 2 (predict an outcome NOT used in synthesis) and especially Layer 3 (real data, never synthesized).",
        red, fs=8.5)

    out_dir = os.path.join(ROOT, "docs", "figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "design_3layer.png")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
