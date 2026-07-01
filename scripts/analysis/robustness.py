"""
External-validity / robustness check for BRM: does the consensus-cost signature
survive (a) a semantically-equivalent rephrasing of the prompt and (b) a
different LLM from a different provider? Reports per-field cross-rater agreement
(Pearson r + ICC(2,1) for absolute agreement) and shows the criterion validity
replicates under every rater.

  baseline  = scores_v2_full.jsonl       (gemini-3.5-flash, prompt V2)
  prompt-var= scores_v2_promptvar.jsonl  (gemini-3.5-flash, prompt V2B paraphrase)
  model-var = scores_v2_gpt5mini.jsonl   (gpt-5-mini,       prompt V2)

  python3 scripts/analysis/robustness.py
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "consensus_cost")
FIELDS = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus",
          "confident_wrong_dominance", "premature_closure", "consensus_cost"]


def load(path):
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("error") and r.get("parse_ok"):
            out[r["group"]] = r
    return out


def icc21(x, y):
    """ICC(2,1): two-way random, single-rater absolute agreement (2 raters)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    M = np.column_stack([x, y])
    grand = M.mean()
    ms_rows = 2 * ((M.mean(axis=1) - grand) ** 2).sum() / (n - 1)        # between targets
    ms_cols = n * ((M.mean(axis=0) - grand) ** 2).sum() / (2 - 1)        # between raters
    resid = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + grand
    ms_err = (resid ** 2).sum() / ((n - 1) * (2 - 1))
    return float((ms_rows - ms_err) / (ms_rows + (ms_cols - ms_err) / n + ms_err))


def agree(base, other, label):
    g = sorted(set(base) & set(other))
    print(f"\n== {label}  (n={len(g)} shared groups) ==")
    print(f"  {'field':26} {'Pearson r':>10} {'ICC(2,1)':>10}")
    rs = []
    for k in FIELDS:
        x = [float(base[i][k]) for i in g]
        y = [float(other[i][k]) for i in g]
        r, _ = stats.pearsonr(x, y)
        ic = icc21(x, y)
        rs.append(r)
        print(f"  {k:26} {r:+10.3f} {ic:10.3f}")
    print(f"  mean Pearson r across fields = {np.mean(rs):+.3f}")
    # criterion validity replication: corr(consensus_cost, final_perf) under this rater
    fc = [float(other[i]["consensus_cost"]) for i in g]
    fp = [float(other[i]["final_perf"]) for i in g]
    rc, pc = stats.pearsonr(fc, fp)
    print(f"  criterion replication: corr(consensus_cost, final_perf) under this rater = {rc:+.3f} (p={pc:.2g})")


def main():
    base = load(os.path.join(RES, "scores_v2_full.jsonl"))
    print(f"baseline (gemini-3.5-flash / V2): n={len(base)}")
    fp = [float(base[i]["consensus_cost"]) for i in base]
    fpp = [float(base[i]["final_perf"]) for i in base]
    rc, _ = stats.pearsonr(fp, fpp)
    print(f"  baseline criterion corr(consensus_cost, final_perf) = {rc:+.3f}")

    pv = os.path.join(RES, "scores_v2_promptvar.jsonl")
    mv = os.path.join(RES, "scores_v2_gpt5mini.jsonl")
    if os.path.exists(pv):
        agree(base, load(pv), "PROMPT robustness: V2 vs V2B paraphrase (same model)")
    else:
        print("\n(prompt-variant file not found yet)")
    if os.path.exists(mv):
        agree(base, load(mv), "MODEL robustness: gemini-3.5-flash vs gpt-5-mini (same prompt)")
    else:
        print("\n(model-variant file not found yet)")


if __name__ == "__main__":
    main()
