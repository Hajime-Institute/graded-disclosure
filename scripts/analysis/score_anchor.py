"""
Score the human-anchor study once annotation_A.csv and annotation_B.csv are
filled in. Produces the convergent-validity evidence the reviewers asked for:

  (1) INTER-CODER reliability  : A vs B per field (ICC(2,1) absolute agreement)
  (2) LLM-HUMAN agreement       : Flash vs the A/B mean per field (ICC(2,1) + r)
  (3) CRITERION (human)         : do the human codes predict objective outcome?

The objective outcome is loaded ONLY here, at analysis time; the coders never saw
it. Partially-filled files are handled (rows with any blank rating are skipped per
field, with a count reported).

  python3 scripts/analysis/score_anchor.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(ROOT, "scripts", "analysis"))
from robustness import icc21  # reuse ICC(2,1)
sys.path.append(os.path.join(ROOT, "scripts", "experiments"))
from run_consensus_cost_scorer import FIELDS_V2, load_group

ANCH = os.path.join(ROOT, "human_anchor")
DELI = os.path.join(ROOT, "data", "real_validation", "delidata_hf")


def read_csv(path):
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["group_id"]] = row
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    # prefer the web-app responses (human_anchor/responses/<task>__<who>.csv);
    # fall back to the hand-filled annotation_A.csv / annotation_B.csv.
    task = sys.argv[1] if len(sys.argv) > 1 else "consensus_cost"
    resp = sorted(glob.glob(os.path.join(ANCH, "responses", f"{task}__*.csv")))
    if len(resp) >= 2:
        print(f"using responses: {[os.path.basename(p) for p in resp[:2]]}")
        A, B = read_csv(resp[0]), read_csv(resp[1])
    else:
        print("using hand-filled annotation_A.csv / annotation_B.csv")
        A = read_csv(os.path.join(ANCH, "annotation_A.csv"))
        B = read_csv(os.path.join(ANCH, "annotation_B.csv"))
    # LLM scores
    llm = {}
    for line in open(os.path.join(ROOT, "results", "consensus_cost", "scores_v2_full.jsonl")):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("error") and r.get("parse_ok"):
            llm[r["group"]] = r
    # objective outcome (analysis-time only)
    outcome = {}
    for f in glob.glob(os.path.join(DELI, "*.tsv")):
        gid = os.path.basename(f)[:8]
        if gid in A:
            try:
                _t, gt = load_group(f)
                outcome[gid] = gt["final_perf"]
            except Exception:
                pass

    groups = [g for g in A if g in B]
    print(f"loaded {len(groups)} shared groups (A & B)\n")

    print("== (1) INTER-CODER A vs B  /  (2) LLM vs human-mean ==")
    print(f"{'field':26}{'n':>4}{'A-B ICC':>9}{'LLM-H ICC':>11}{'LLM-H r':>9}")
    for k in FIELDS_V2:
        a = [(g, num(A[g][k]), num(B[g][k])) for g in groups]
        a = [(g, x, y) for g, x, y in a if x is not None and y is not None]
        if len(a) < 10:
            print(f"{k:26}{len(a):>4}   (too few filled rows)")
            continue
        gg = [g for g, _, _ in a]
        av = np.array([x for _, x, _ in a]); bv = np.array([y for _, _, y in a])
        hmean = (av + bv) / 2
        ab_icc = icc21(av, bv) if av.std() > 0 and bv.std() > 0 else float("nan")
        lv = np.array([num(llm[g][k]) for g in gg], float)
        lh_icc = icc21(lv, hmean) if lv.std() > 0 and hmean.std() > 0 else float("nan")
        lh_r = stats.pearsonr(lv, hmean)[0] if lv.std() > 0 and hmean.std() > 0 else float("nan")
        print(f"{k:26}{len(a):>4}{ab_icc:>9.3f}{lh_icc:>11.3f}{lh_r:>9.3f}")

    print("\n== (3) CRITERION: human codes vs objective final performance ==")
    for k in ["consensus_cost", "suppression", "dissent_integrated"]:
        rows = [(num(A[g][k]), num(B[g][k]), outcome.get(g)) for g in groups]
        rows = [(a, b, o) for a, b, o in rows if a is not None and b is not None and o is not None]
        if len(rows) < 10:
            print(f"  {k:20} (too few filled rows)")
            continue
        hmean = np.array([(a + b) / 2 for a, b, _ in rows])
        out = np.array([o for _, _, o in rows], float)
        r, p = stats.pearsonr(hmean, out)
        print(f"  corr(human {k:20}, final_perf) = {r:+.3f} (p={p:.3g}, n={len(rows)})")

    print("\nbenchmarks: ICC>=.75 'good', >=.60 'acceptable' for behavioral coding.")


if __name__ == "__main__":
    main()
