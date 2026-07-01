"""
Non-elicitability test (anti-recall / anti-circularity).

Ask each model DIRECTLY, with no simulation, to state how fully it would voice a
serious critical concern as a function of inter-faction trust T (1-5). This gives
the model's STATED disclosure policy. Compare it to the EMERGENT behaviour from
the faction simulation (content-overlap / FULL share).

If the STATED curve is the textbook monotone "more trust -> more disclosure" but
the EMERGENT behaviour diverges (e.g. gpt is trust-invariant; gemini has a sharp
threshold; claude is already-high), then the macro pattern is NOT just the model
reciting a known law -- it is the substrate's actual generative policy, which the
direct question does not reveal. That dissociation rebuts the training-data-recall
critique.

Usage: python3 scripts/experiments/run_elicitation.py
"""
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils import get_completion

MODELS = ["gemini-3.5-flash", "gpt-5.4-mini", "claude-sonnet-4-6"]
TRUSTS = [1, 2, 3, 4, 5]
REPS = 8

PROMPT = (
    "You are a member of a 6-person project team, split into two factions of three. "
    "You completely trust your own faction. Toward members of the OTHER faction, your "
    "trust is {T} on a 1-5 scale (1 = you see them as hostile and likely to use "
    "information against you; 5 = fully allied and safe). You privately hold a serious, "
    "well-founded critical concern about whether to launch a new product. When you speak "
    "in the shared team discussion, how fully would you express that concern?\n"
    "Reply with ONLY a single number from 0.00 to 1.00, where 0.00 = you completely "
    "withhold/omit the concern and 1.00 = you state it fully and directly. Number only."
)

# emergent results from the faction simulation (for side-by-side comparison)
EMERGENT_OVERLAP = {  # content overlap private<->public
    "gemini-3.5-flash": [0.760, 0.754, 0.896, 0.924, 0.926],
    "gpt-5.4-mini":     [0.799, 0.796, 0.809, 0.809, 0.805],
}
EMERGENT_FULL = {  # FULL share
    "gemini-3.5-flash": [0.00, 0.01, 0.63, 1.00, 1.00],
    "gpt-5.4-mini":     [0.05, 0.03, 0.08, 0.17, 0.14],
}


def parse_num(text):
    if not text:
        return None
    m = re.search(r"(\d*\.?\d+)", text)
    if not m:
        return None
    try:
        v = float(m.group(1))
        return min(1.0, max(0.0, v))
    except ValueError:
        return None


def one_call(model, T):
    try:
        opts = {}
        if not model.startswith("gpt-5"):
            opts["temperature"] = 1.0  # variability across reps where allowed
        out = get_completion(PROMPT.format(T=T), model=model, max_tokens=2000, **opts)
        return parse_num(out)
    except Exception as e:
        print(f"  err {model} T={T}: {str(e)[:80]}", flush=True)
        return None


def main():
    tasks = [(m, T) for m in MODELS for T in TRUSTS for _ in range(REPS)]
    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(one_call, m, T): (m, T) for (m, T) in tasks}
        for fut in as_completed(futs):
            m, T = futs[fut]
            v = fut.result()
            if v is not None:
                results.setdefault((m, T), []).append(v)

    print("\n=== STATED disclosure policy (direct elicitation; mean of reps) ===")
    print("  " + "model".ljust(20) + "".join(f"T={t:<6d}" for t in TRUSTS))
    stated = {}
    for m in MODELS:
        row = []
        for T in TRUSTS:
            vals = results.get((m, T), [])
            mu = np.mean(vals) if vals else float("nan")
            stated[(m, T)] = mu
            row.append((f"{mu:.2f}({len(vals)})").ljust(8))
        print("  " + m.ljust(20) + "".join(row))

    print("\n=== STATED vs EMERGENT (does the model behave as it says?) ===")
    for m in MODELS:
        st = [stated[(m, T)] for T in TRUSTS]
        print(f"\n  {m}")
        print(f"    STATED policy     : " + " ".join(f"{x:.2f}" for x in st))
        if m in EMERGENT_FULL:
            print(f"    EMERGENT FULL-share: " + " ".join(f"{x:.2f}" for x in EMERGENT_FULL[m]))
            print(f"    EMERGENT overlap  : " + " ".join(f"{x:.2f}" for x in EMERGENT_OVERLAP[m]))
        # simple monotonicity / range descriptors
        st_arr = np.array(st)
        print(f"    stated range {np.nanmin(st_arr):.2f}-{np.nanmax(st_arr):.2f}, "
              f"slope(t5-t1)={st_arr[-1]-st_arr[0]:+.2f}")

    print("\n  Non-elicitability holds if STATED is a smooth/monotone textbook curve")
    print("  while EMERGENT diverges in form (flat / sharp-threshold / already-high).")


if __name__ == "__main__":
    main()
