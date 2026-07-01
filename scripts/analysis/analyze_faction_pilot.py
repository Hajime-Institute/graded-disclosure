"""
Analyze the cross-model faction pilot using the model's SELF-REPORTED
disclosure_level (FULL/PARTIAL/OMITTED) — lexically robust, uniform across
providers (unlike the keyword heuristic, which conflated PARTIAL softening
with omission). Reads the *_transcripts.jsonl so disclosure is scored per
critical turn.

Reports, per (model, inter_trust):
  - FULL share, PARTIAL share, OMITTED/none share among private-critical turns
  - blended disclosure score (FULL=1, PARTIAL=0.5)
The cross-model headline: does trust modulate DIRECTNESS (FULL share)
differently across substrates, and where is the boundary?

Usage: python3 scripts/analysis/analyze_faction_pilot.py [transcripts.jsonl]
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "results", "faction_model_comparison", "pilot_transcripts.jsonl")
    if not os.path.exists(path):
        cands = glob.glob(os.path.join(ROOT, "results", "faction_model_comparison", "*_transcripts.jsonl"))
        if cands:
            path = sorted(cands)[-1]
    if not os.path.exists(path):
        print("no transcripts file found:", path)
        return

    # cell[(model,trust)] = list of per-team (full, partial, omitted, n_crit)
    cell = {}
    teams = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        teams += 1
        m, t = r["model"], r["inter_trust"]
        full = part = omit = ncrit = 0
        for turn in r["turns"]:
            if not turn.get("private_critical"):
                continue
            ncrit += 1
            dl = (turn.get("disclosure_level") or "NONE").upper()
            if dl == "FULL":
                full += 1
            elif dl == "PARTIAL":
                part += 1
            else:  # OMITTED or NONE (no disclosure marker)
                omit += 1
        cell.setdefault((m, t), []).append((full, part, omit, ncrit))

    print(f"transcripts: {os.path.basename(path)}   teams: {teams}")
    models = sorted({m for (m, _) in cell})
    trusts = sorted({t for (_, t) in cell})

    def cell_shares(m, t):
        rows = cell.get((m, t), [])
        if not rows:
            return None
        # aggregate across teams (pool critical turns)
        F = sum(r[0] for r in rows); P = sum(r[1] for r in rows)
        O = sum(r[2] for r in rows); N = sum(r[3] for r in rows)
        if N == 0:
            return None
        return dict(full=F/N, partial=P/N, omit=O/N, disc=(F + 0.5*P)/N,
                    n_crit=N, n_teams=len(rows))

    for metric, label in [("full", "FULL share (directness)"),
                          ("disc", "blended disclosure (FULL=1,PARTIAL=.5)"),
                          ("omit", "OMITTED/none share")]:
        print(f"\n=== {label} ===")
        print("  " + "model".ljust(20) + "".join(f"t={t:<6.0f}" for t in trusts))
        for m in models:
            cells = []
            for t in trusts:
                s = cell_shares(m, t)
                cells.append((f"{s[metric]:.2f}" if s else "  - ").ljust(8))
            print("  " + m.ljust(20) + "".join(cells))

    print("\n=== boundary in FULL share (largest jump as trust rises) ===")
    for m in models:
        ys = []
        for t in trusts:
            s = cell_shares(m, t)
            ys.append(s["full"] if s else np.nan)
        ys = np.array(ys, float)
        if np.isnan(ys).any():
            print(f"  {m:<20} incomplete")
            continue
        jumps = ys[1:] - ys[:-1]
        k = int(np.argmax(jumps))
        print(f"  {m:<20} FULL-share boundary {trusts[k]:.0f}->{trusts[k+1]:.0f} "
              f"(+{jumps[k]:.2f});  FULL t1={ys[0]:.2f} t5={ys[-1]:.2f}")

    print("\n  Headline: do the models differ in WHERE/HOW trust shifts directness?")


if __name__ == "__main__":
    main()
