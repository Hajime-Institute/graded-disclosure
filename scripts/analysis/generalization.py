"""
Within-DeliData generalization (addresses the "single sample / overfit to one
configuration" objection, short of a second task type):

  (1) STRATIFIED criterion validity -- does the behavioral-PS composite predict
      objective outcome, and does the correct-dissenter effect hold, SEPARATELY
      in small (3-4 person) vs large (5+ person) groups?
  (2) PROBLEM-CLUSTERED cross-validation -- incremental CV-R2 with folds defined
      by Wason card-set, so train and test never share a problem instance. Shows
      the predictive validity generalizes to UNSEEN problem instances (not just
      unseen groups). NOTE: same task TYPE (Wason); cross-task-type generalization
      needs a different corpus (AMI, structure-only).

  python3 scripts/analysis/generalization.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(ROOT, "scripts", "analysis"))
from correct_dissenter import abandonment_target, cvr2, _ols_predict  # reuse verified code

DELI = os.path.join(ROOT, "data", "real_validation", "delidata_hf")
POS = ["dissent_integrated"]
NEG = ["suppression", "fake_consensus", "confident_wrong_dominance", "premature_closure", "consensus_cost"]
COUNTS = ["probing_rate", "reasoning_rate", "disagree_rate", "agree_rate"]


def group_meta():
    """group_id -> (n_speakers, card_set)."""
    meta = {}
    for f in sorted(glob.glob(os.path.join(DELI, "*.tsv"))):
        d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        gid = os.path.basename(f)[:8]
        spk = d[d["message_type"].isin(["MESSAGE", "SUBMIT"])]["origin"]
        n = spk.nunique()
        init = d[d["message_type"] == "INITIAL"]
        cs = ""
        if len(init) and "&&" in init.iloc[0]["original_text"]:
            cs = init.iloc[0]["original_text"].split("&&")[-1].strip()
        meta[gid] = (n, cs)
    return meta


def clustered_cvr2(X, y, clusters, n_splits=5, n_repeats=20, seed=7):
    """CV-R2 where each cluster (card-set) is wholly in train OR test."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    uniq = sorted(set(clusters))
    cl_idx = {c: i for i, c in enumerate(uniq)}
    cid = np.array([cl_idx[c] for c in clusters])
    out = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        perm = rng.permutation(len(uniq))
        buckets = np.array_split(perm, n_splits)
        oof = np.full(len(y), np.nan)
        for k in range(n_splits):
            te_cl = set(buckets[k].tolist())
            te = np.array([i for i in range(len(y)) if cid[i] in te_cl])
            tr = np.array([i for i in range(len(y)) if cid[i] not in te_cl])
            if len(te) == 0 or len(tr) == 0:
                continue
            oof[te] = _ols_predict(X[tr], y[tr], X[te])
        m = ~np.isnan(oof)
        out.append(1 - np.sum((y[m] - oof[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))
    return float(np.mean(out))


def main():
    path = os.path.join(ROOT, "results", "consensus_cost", "scores_v2_full.jsonl")
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if not r.get("error") and r.get("parse_ok")]
    meta = group_meta()
    tgt = {}
    for f in sorted(glob.glob(os.path.join(DELI, "*.tsv"))):
        t = abandonment_target(f)
        if t:
            tgt[t["group"]] = t

    for r in recs:
        z = []
        for k in POS + NEG:
            r[f"_z_{k}"] = float(r[k])
        n, cs = meta.get(r["group"], (np.nan, ""))
        r["_size"] = n
        r["_cards"] = cs

    def composite(rs):
        cols = POS + NEG
        Z = {}
        for k in cols:
            v = np.array([float(r[k]) for r in rs])
            Z[k] = (v - v.mean()) / (v.std(ddof=1) + 1e-9)
        comp = np.mean([Z[k] if k in POS else -Z[k] for k in cols], axis=0)
        return comp

    print(f"n={len(recs)} groups; sizes: {pd.Series([r['_size'] for r in recs]).value_counts().to_dict()}")

    # (1) stratified criterion + correct-dissenter
    print("\n== (1) STRATIFIED by group size ==")
    for label, lo, hi in [("small (3-4)", 3, 4), ("large (5+)", 5, 99)]:
        sub = [r for r in recs if lo <= r["_size"] <= hi]
        comp = composite(sub)
        final = np.array([float(r["final_perf"]) for r in sub])
        rc, pc = stats.pearsonr(comp, final)
        # correct-dissenter within stratum
        gg = [(c, r) for c, r in zip(comp, sub) if r["group"] in tgt and tgt[r["group"]]["ever_correct"] > 0]
        cc = np.array([c for c, _ in gg])
        ma = np.array([tgt[r["group"]]["minority_abandon"] for _, r in gg], float)
        rm, pm = stats.pearsonr(cc, ma) if len(cc) > 10 and ma.std() > 0 else (np.nan, np.nan)
        print(f"  {label:12} n={len(sub):3}  criterion(composite,final) r={rc:+.3f} (p={pc:.2g})  | "
              f"corr(composite, minority_abandon) r={rm:+.3f} (p={pm:.2g}) [n={len(cc)}]")

    # (2) problem-clustered CV (no card-set shared train/test)
    print("\n== (2) PROBLEM-CLUSTERED CV: incremental over start+n_msg, folds = card-set ==")
    y = np.array([float(r["final_perf"]) for r in recs])
    init = np.array([float(r["init_perf"]) for r in recs])
    nmsg = np.array([float(r["n_msg"]) for r in recs])
    SIG = POS + NEG + ["dissent_surfaced"]
    flash = np.column_stack([np.array([float(r[k]) for r in recs]) for k in SIG])
    counts = np.column_stack([np.array([float(r[c] ) for r in recs]) for c in COUNTS])
    clusters = [r["_cards"] for r in recs]
    base = np.column_stack([init, nmsg])
    Xc = np.column_stack([init, nmsg, counts])
    Xf = np.column_stack([init, nmsg, flash])
    # standard (group-level) CV vs clustered (problem-level) CV
    for name, fn in [("standard CV (random groups)", cvr2),
                     ("clustered CV (unseen card-sets)", lambda X, yy: clustered_cvr2(X, yy, clusters))]:
        rb, rc2, rf = fn(base, y), fn(Xc, y), fn(Xf, y)
        print(f"  {name:32}  base={rb:.3f}  +counts={rc2:.3f} ({rc2-rb:+.3f})  +flash={rf:.3f} ({rf-rb:+.3f})")


if __name__ == "__main__":
    main()
