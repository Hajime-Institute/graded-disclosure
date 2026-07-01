"""
Treat the 7 Flash instrument fields as items of ONE behavioral scale and check
it psychometrically, so the instrument can be reported as a single
"behavioral psychological-safety" score (like a survey scale score) rather than
7 loose correlations.

Sign-aligned so HIGH = more psychologically safe (genuine, low-cost consensus):
  + dissent_surfaced, + dissent_integrated
  - suppression, - fake_consensus, - confident_wrong_dominance,
  - premature_closure, - consensus_cost

Reports: Cronbach's alpha, item-total correlations, and the single composite's
criterion validity (objective final_perf, and the correct-dissenter suppression
target). No new model calls.

  python3 scripts/analysis/ps_composite.py results/consensus_cost/scores_v2_full.jsonl
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(ROOT, "scripts", "analysis"))
from correct_dissenter import abandonment_target  # reuse the verified target derivation

POS = ["dissent_surfaced", "dissent_integrated"]
NEG = ["suppression", "fake_consensus", "confident_wrong_dominance",
       "premature_closure", "consensus_cost"]


def cronbach_alpha(items):
    """items: (n_subjects, k_items) already sign-aligned."""
    items = np.asarray(items, float)
    k = items.shape[1]
    item_var = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_var / total_var)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/consensus_cost/scores_v2_full.jsonl"
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if not r.get("error") and r.get("parse_ok")]
    print(f"loaded {len(recs)} groups\n")

    fields = POS + NEG
    # z-score each field, then flip NEG so all point the same way (high = safe)
    Z = {}
    for k in fields:
        v = np.array([float(r[k]) for r in recs], float)
        z = (v - v.mean()) / v.std(ddof=1)
        Z[k] = z if k in POS else -z
    items = np.column_stack([Z[k] for k in fields])

    alpha = cronbach_alpha(items)
    print(f"== ONE behavioral PS scale from 7 instrument items ==")
    print(f"Cronbach's alpha = {alpha:.3f}   (k={len(fields)} items, n={len(recs)})")
    print("  (Edmondson's own 7-item PS survey scale: alpha=.82 for reference)\n")

    composite = items.mean(axis=1)  # the single behavioral-PS score
    print("item-total correlations (item vs sum-of-rest, sign-aligned):")
    for j, k in enumerate(fields):
        rest = np.delete(items, j, axis=1).mean(axis=1)
        r, _ = stats.pearsonr(items[:, j], rest)
        print(f"  {k:26} r = {r:+.3f}")

    # criterion validity of the single composite
    final = np.array([float(r["final_perf"]) for r in recs])
    net = np.array([float(r["net"]) for r in recs])
    rf, pf = stats.pearsonr(composite, final)
    rn, pn = stats.pearsonr(composite, net)
    print(f"\n== criterion validity of the 7-item composite (high = safe) ==")
    print(f"  corr(7-item composite, final objective perf) = {rf:+.3f} (p={pf:.4g})")
    print(f"  corr(7-item composite, net change)           = {rn:+.3f} (p={pn:.4g})")

    # The REPORTED instrument in the paper is the 6-item composite (drop
    # dissent_surfaced, the off-factor voicing facet). This is the headline number.
    six = [k for k in fields if k != "dissent_surfaced"]
    comp6 = np.column_stack([Z[k] for k in six]).mean(axis=1)
    a6 = cronbach_alpha(np.column_stack([Z[k] for k in six]))
    r6f, p6f = stats.pearsonr(comp6, final)
    r6n, p6n = stats.pearsonr(comp6, net)
    rds = stats.pearsonr(Z["dissent_surfaced"], final)[0]
    print(f"\n== REPORTED 6-item composite (drop dissent_surfaced); paper's headline ==")
    print(f"  Cronbach's alpha (6-item)                    = {a6:.3f}")
    print(f"  corr(6-item composite, final objective perf) = {r6f:+.3f} (p={p6f:.4g})")
    print(f"  corr(6-item composite, net change)           = {r6n:+.3f} (p={p6n:.4g})")
    print(f"  voicing facet (dissent_surfaced) ~ final     = {rds:+.3f}")

    # vs the correct-dissenter suppression target (PS-specific)
    tgt = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "real_validation", "delidata_hf", "*.tsv"))):
        t = abandonment_target(f)
        if t:
            tgt[t["group"]] = t
    comp_by_g = {r["group"]: c for r, c in zip(recs, composite)}
    g_both = [g for g in comp_by_g if g in tgt and tgt[g]["ever_correct"] > 0]
    cc = np.array([comp_by_g[g] for g in g_both])
    ma = np.array([tgt[g]["minority_abandon"] for g in g_both], float)
    pr = np.array([tgt[g]["peak_regret"] for g in g_both], float)
    rm, pm = stats.pearsonr(cc, ma)
    rr, pp = stats.pearsonr(cc, pr)
    print(f"\n== PS-specific criterion (n={len(g_both)} groups where someone held correct) ==")
    print(f"  corr(PS-composite, minority/suppressed abandonment) = {rm:+.3f} (p={pm:.4g})")
    print(f"  corr(PS-composite, peak_regret)                     = {rr:+.3f} (p={pp:.4g})")
    print("  (negative = lower behavioral PS -> more correct-dissenter suppression, as predicted)")


if __name__ == "__main__":
    main()
