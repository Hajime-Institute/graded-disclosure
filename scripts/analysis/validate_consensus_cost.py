"""
Validate the Flash-3.5 behavioral consensus-cost instrument on DeliData,
on three NON-CIRCULAR anchors:

  (1) CRITERION  : does the signature (model is blind to outcome) predict the
                   OBJECTIVE deliberation result (net / final team_performance)?
  (2) CONVERGENT : does it align with independent HUMAN annotations
                   (probing / reasoning / agree / disagree rates)?
  (3) INCREMENTAL: does the LLM reading BEAT the crude human-annotation-count
                   floor (the Route-C gate gave counts dCV-R2 = +0.042)?

Plus the psychological-safety TAIL test: is measured consensus_cost / suppression
higher in groups that deliberation HARMED (net < 0)?

  python3 scripts/analysis/validate_consensus_cost.py results/consensus_cost/scores_full.jsonl
"""
import json
import os
import sys
import numpy as np
from scipy import stats

SIG_ALL = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus",
           "confident_wrong_dominance", "premature_closure", "consensus_cost"]
COUNTS = ["probing_rate", "reasoning_rate", "disagree_rate", "agree_rate"]


def _ols_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


def cvr2(X, y, n_splits=5, n_repeats=20, seed=7):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    out = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        folds = np.array_split(rng.permutation(n), n_splits)
        oof = np.full(n, np.nan)
        for k in range(n_splits):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
            oof[te] = _ols_predict(X[tr], y[tr], X[te])
        out.append(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(np.mean(out))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/consensus_cost/scores_full.jsonl"
    recs = []
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("error") and r.get("parse_ok"):
            recs.append(r)
    n = len(recs)
    print(f"loaded {n} scored groups from {path}\n")
    if n < 30:
        print("too few groups parsed; run the scorer first."); return
    SIG = [k for k in SIG_ALL if k in recs[0]]
    print(f"signature fields: {SIG}\n")

    def col(k):
        return np.array([float(r[k]) for r in recs], float)

    net = col("net")
    init_perf, final_perf = col("init_perf"), col("final_perf")

    print("== (1) CRITERION: corr(signature, objective outcome) ==")
    print(f"{'field':20} {'r vs net':>10} {'p':>8}   {'r vs final':>10} {'p':>8}")
    for k in SIG:
        v = col(k)
        r1, p1 = stats.pearsonr(v, net)
        r2, p2 = stats.pearsonr(v, final_perf)
        print(f"{k:20} {r1:+10.3f} {p1:8.4f}   {r2:+10.3f} {p2:8.4f}")

    print("\n== (2) CONVERGENT: corr(signature, human annotation rates) ==")
    print(f"{'':20} " + " ".join(f"{c[:9]:>10}" for c in COUNTS))
    for k in SIG:
        v = col(k)
        cells = []
        for c in COUNTS:
            rr, _ = stats.pearsonr(v, col(c))
            cells.append(f"{rr:+10.3f}")
        print(f"{k:20} " + " ".join(cells))

    print("\n== (3) INCREMENTAL: predict final_perf (control = starting perf) ==")
    y = final_perf
    Xinit = np.column_stack([init_perf])
    Xcounts = np.column_stack([init_perf] + [col(c) for c in COUNTS])
    Xflash = np.column_stack([init_perf] + [col(k) for k in SIG])
    Xboth = np.column_stack([init_perf] + [col(c) for c in COUNTS] + [col(k) for k in SIG])
    r_init = cvr2(Xinit, y)
    r_counts = cvr2(Xcounts, y)
    r_flash = cvr2(Xflash, y)
    r_both = cvr2(Xboth, y)
    print(f"  CV-R2  start only                 = {r_init:.3f}")
    print(f"  CV-R2  start + human counts        = {r_counts:.3f}   (counts add {r_counts-r_init:+.3f})")
    print(f"  CV-R2  start + FLASH signature     = {r_flash:.3f}   (flash add {r_flash-r_init:+.3f})")
    print(f"  CV-R2  start + counts + flash      = {r_both:.3f}   (flash adds OVER counts {r_both-r_counts:+.3f})")
    print(f"  -> instrument beats the count floor: {'YES' if r_flash > r_counts else 'NO'}; "
          f"adds over counts: {'YES' if r_both - r_counts > 0.005 else 'NO'}")

    print("\n== (4) ROBUSTNESS: is the signal just transcript length / engagement? ==")
    nmsg = col("n_msg")
    for k in SIG:
        rr, pp = stats.pearsonr(col(k), nmsg)
        print(f"  corr({k:18}, n_msg) = {rr:+.3f}  p={pp:.4f}")
    Xinit2 = np.column_stack([init_perf, nmsg])
    Xcounts2 = np.column_stack([init_perf, nmsg] + [col(c) for c in COUNTS])
    Xflash2 = np.column_stack([init_perf, nmsg] + [col(k) for k in SIG])
    Xboth2 = np.column_stack([init_perf, nmsg] + [col(c) for c in COUNTS] + [col(k) for k in SIG])
    r_i2, r_c2, r_f2, r_b2 = cvr2(Xinit2, y), cvr2(Xcounts2, y), cvr2(Xflash2, y), cvr2(Xboth2, y)
    print(f"  controlling for start + n_msg:")
    print(f"    start+n_msg                      = {r_i2:.3f}")
    print(f"    + human counts                   = {r_c2:.3f}  ({r_c2-r_i2:+.3f})")
    print(f"    + FLASH signature                = {r_f2:.3f}  ({r_f2-r_i2:+.3f})")
    print(f"    + counts + flash                 = {r_b2:.3f}  (flash over counts {r_b2-r_c2:+.3f})")

    if recs[0].get("n_reps", 1) and recs[0].get("n_reps", 1) >= 2 and "reps_raw" in recs[0]:
        print("\n== RELIABILITY: test-retest across ensemble reps ==")
        print(f"{'field':20} {'retest r(rep0,rep1)':>20} {'p':>8} {'mean within-SD':>16}")
        for k in SIG:
            r0, r1, sds = [], [], []
            for r in recs:
                vals = (r.get("reps_raw") or {}).get(k) or []
                if len(vals) >= 2:
                    r0.append(vals[0]); r1.append(vals[1])
                    sds.append(np.std(vals))
            if len(r0) >= 10 and np.std(r0) > 0 and np.std(r1) > 0:
                rr, pp = stats.pearsonr(r0, r1)
                print(f"{k:20} {rr:+20.3f} {pp:8.4f} {np.mean(sds):16.3f}")
            else:
                print(f"{k:20} {'n/a':>20} {'':>8} {np.mean(sds) if sds else float('nan'):16.3f}")

    print("\n== PS TAIL: did deliberation HARM track measured cost? ==")
    harmed = net < 0
    for k in ["consensus_cost", "suppression", "fake_consensus"]:
        v = col(k)
        t, p = stats.ttest_ind(v[harmed], v[~harmed], equal_var=False)
        print(f"  {k:16} harmed(n={harmed.sum()}) mean={v[harmed].mean():.2f} vs "
              f"ok mean={v[~harmed].mean():.2f}   t={t:+.2f} p={p:.4f}")


if __name__ == "__main__":
    main()
