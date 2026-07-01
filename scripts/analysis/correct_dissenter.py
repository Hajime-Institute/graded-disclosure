"""
SHARPER, PS-SPECIFIC TARGET: correct-dissenter abandonment.

The aggregate `net` (final - init team_performance) is a noisy PS criterion:
deliberation can harm for reasons other than suppression (e.g. confident-wrong
persuasion of an already-wrong group). This script derives a criterion that
directly tests the SUPPRESSION mechanism that psychological safety is about:

    Did a member who HELD the correct answer get talked out of it?

The DeliData task is the Wason selection task with the rule "vowels => even", so
the correct card set is deterministically {the odd-number card, the vowel card}
(verified: at every team_performance==1.0 timestep, every member holds exactly
that set; 826/826 matches, 0 mismatches across all 500 groups).

For each group we reconstruct the per-member solution timeline from
`sol_tracker_all` and compute, relative to that recovered correct set C:

  abandon_any      : >=1 member held C at some point but NOT at the end (binary)
  n_abandon        : how many distinct members abandoned C
  minority_abandon : >=1 member abandoned C *from a minority position* (others
                     mostly held non-C at the time) -- textbook suppression of
                     correct dissent (binary)
  peak_regret      : max over time of (frac members correct) - (final frac
                     correct); how much correct-consensus the group LOST (graded)

We then ask whether the Flash instrument (blind to correctness) predicts these
suppression-specific targets -- and whether it does so more cleanly than it
predicts aggregate net (the weak PS-tail in validate_consensus_cost.py).

  python3 scripts/analysis/correct_dissenter.py results/consensus_cost/scores_v2_full.jsonl
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DELI = os.path.join(ROOT, "data", "real_validation", "delidata_hf")
VOW = set("AEIOU")
SIG_ALL = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus",
           "confident_wrong_dominance", "premature_closure", "consensus_cost"]


def correct_set(cards):
    cs = [c.strip().upper() for c in cards.split(",") if c.strip()]
    vow = [c for c in cs if c in VOW]
    odd = [c for c in cs if c.isdigit() and int(c) % 2 == 1]
    return frozenset(vow + odd)


def abandonment_target(f):
    d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    init = d[d["message_type"] == "INITIAL"]
    if not len(init):
        return None
    ot = init.iloc[0]["original_text"]
    cards = ot.split("&&")[-1] if "&&" in ot else ""
    C = correct_set(cards)
    if len(C) != 2:
        return None

    # per-member solution timeline (states where sol_tracker_all parses)
    states = []  # list of dict{member: frozenset}
    for _, r in d.iterrows():
        try:
            sol = json.loads(r["sol_tracker_all"])
        except Exception:
            continue
        states.append({m: frozenset(x.upper() for x in v) for m, v in sol.items()})
    if len(states) < 2:
        return None

    members = sorted({m for st in states for m in st})
    final = states[-1]

    ever_correct = {m for m in members if any(st.get(m) == C for st in states)}
    final_correct = {m for m in members if final.get(m) == C}
    abandoners = ever_correct - final_correct

    # minority abandonment: at the moment a member LAST held C, did most others
    # hold a non-C set? (correct member in the minority who then dropped C)
    minority_abandon = False
    for m in abandoners:
        # find last index where m held C
        last_c = max(i for i, st in enumerate(states) if st.get(m) == C)
        st = states[last_c]
        others = [o for o in st if o != m]
        if others:
            others_correct = np.mean([st.get(o) == C for o in others])
            if others_correct < 0.5:
                minority_abandon = True
                break

    # graded: how much correct-consensus was lost from its peak to the end
    frac_correct = [np.mean([st.get(o) == C for o in st]) if st else 0.0 for st in states]
    peak_regret = float(max(frac_correct) - frac_correct[-1])

    return dict(
        group=os.path.basename(f)[:8],
        n_members=len(members),
        ever_correct=len(ever_correct),
        abandon_any=int(len(abandoners) > 0),
        n_abandon=len(abandoners),
        minority_abandon=int(minority_abandon),
        peak_regret=peak_regret,
        peak_frac_correct=float(max(frac_correct)),
        final_frac_correct=float(frac_correct[-1]),
    )


def _ols_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


def _resid(y, C):
    """residual of y after regressing on controls C (with intercept)."""
    A = np.column_stack([np.ones(len(y)), C])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def partial_corr(x, y, C):
    """Pearson corr of x and y after partialling out controls C from both."""
    rx, ry = _resid(np.asarray(x, float), C), _resid(np.asarray(y, float), C)
    return stats.pearsonr(rx, ry)


def cvr2(X, y, n_splits=5, n_repeats=20, seed=7):
    X, y = np.asarray(X, float), np.asarray(y, float)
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
    scores_path = sys.argv[1] if len(sys.argv) > 1 else "results/consensus_cost/scores_v2_full.jsonl"

    # 1) derive abandonment targets from raw transcripts (no LLM)
    tgt = {}
    for f in sorted(glob.glob(os.path.join(DELI, "*.tsv"))):
        t = abandonment_target(f)
        if t:
            tgt[t["group"]] = t
    print(f"derived abandonment targets for {len(tgt)} groups")
    n_ever = sum(1 for t in tgt.values() if t["ever_correct"] > 0)
    n_aband = sum(t["abandon_any"] for t in tgt.values())
    n_min = sum(t["minority_abandon"] for t in tgt.values())
    print(f"  groups where >=1 member EVER held correct: {n_ever}")
    print(f"  groups with correct-dissenter abandonment: {n_aband}")
    print(f"  groups with MINORITY (suppressed) abandonment: {n_min}")
    print(f"  mean peak_regret = {np.mean([t['peak_regret'] for t in tgt.values()]):.3f}\n")

    # 2) join to the instrument scores
    recs = []
    for line in open(os.path.join(ROOT, scores_path) if not os.path.isabs(scores_path) else scores_path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("error") or not r.get("parse_ok"):
            continue
        g = r["group"]
        if g in tgt:
            recs.append({**r, **{f"_{k}": v for k, v in tgt[g].items()}})
    n = len(recs)
    print(f"joined instrument scores: {n} groups\n")
    if n < 30:
        print("too few; run scorer first."); return
    SIG = [k for k in SIG_ALL if k in recs[0]]

    def col(k):
        return np.array([float(r[k]) for r in recs], float)

    # condition analyses on groups where someone actually held the correct
    # answer (abandonment is only meaningful there)
    had = np.array([r["_ever_correct"] > 0 for r in recs])
    print(f"== restricting to {had.sum()} groups where >=1 member held correct ==\n")

    print("== CRITERION: corr(instrument, suppression-specific targets) ==")
    targets = {"abandon_any": "_abandon_any", "n_abandon": "_n_abandon",
               "minority_abandon": "_minority_abandon", "peak_regret": "_peak_regret"}
    header = "  " + f"{'field':22}" + "".join(f"{t:>16}" for t in targets)
    print(header)
    for k in SIG:
        v = col(k)[had]
        cells = []
        for tk in targets.values():
            yv = col(tk)[had]
            if v.std() > 0 and yv.std() > 0:
                rr, pp = stats.pearsonr(v, yv)
                cells.append(f"{rr:+.3f}({pp:.3f})")
            else:
                cells.append("n/a")
        print("  " + f"{k:22}" + "".join(f"{c:>16}" for c in cells))

    print("\n== compare: does the instrument predict net just as 'cleanly'? ==")
    net = col("net")[had]
    for k in ["consensus_cost", "suppression", "confident_wrong_dominance", "premature_closure"]:
        v = col(k)[had]
        r_net, p_net = stats.pearsonr(v, net)
        r_min, p_min = stats.pearsonr(v, col("_minority_abandon")[had])
        r_reg, p_reg = stats.pearsonr(v, col("_peak_regret")[had])
        print(f"  {k:26} net r={r_net:+.3f}(p={p_net:.3f})  "
              f"minority_abandon r={r_min:+.3f}(p={p_min:.3f})  peak_regret r={r_reg:+.3f}(p={p_reg:.3f})")

    sub = [r for r, h in zip(recs, had) if h]

    def c2(k):
        return np.array([float(r[k]) for r in sub], float)

    def zc(k):
        v = c2(k)
        return (v - v.mean()) / (v.std() + 1e-9)

    # a single SUPPRESSION INDEX (one feature) so the incremental test is not a
    # 7-parameter overfit. High = costly/suppressive: the suppression family
    # minus the one prosocial field (dissent_integrated).
    bad = ["suppression", "fake_consensus", "confident_wrong_dominance",
           "premature_closure", "consensus_cost"]
    supp_index = np.mean([zc(k) for k in bad if k in SIG], axis=0) - \
        (zc("dissent_integrated") if "dissent_integrated" in SIG else 0)
    r_idx, p_idx = stats.pearsonr(supp_index, c2("_minority_abandon"))
    print("\n== SUPPRESSION INDEX (1 composite feature) ==")
    print(f"  corr(supp_index, minority_abandon) = {r_idx:+.3f} (p={p_idx:.4f})")

    print("\n== INCREMENTAL: predict peak_regret; control = peak_correct + n_msg ==")
    y = c2("_peak_regret")
    ctrl = np.column_stack([c2("_peak_frac_correct"), c2("n_msg")])
    Xidx = np.column_stack([c2("_peak_frac_correct"), c2("n_msg"), supp_index])
    Xall = np.column_stack([c2("_peak_frac_correct"), c2("n_msg")] + [c2(k) for k in SIG])
    r0, ri, ra = cvr2(ctrl, y), cvr2(Xidx, y), cvr2(Xall, y)
    print(f"  CV-R2 control (peak_correct + n_msg) = {r0:.3f}")
    print(f"  CV-R2 + suppression INDEX (1 feat)   = {ri:.3f}   (adds {ri - r0:+.3f})")
    print(f"  CV-R2 + all 7 flash fields           = {ra:.3f}   (adds {ra - r0:+.3f})")

    print("\n== INCREMENTAL: predict minority_abandon (binary); control = n_msg + ever_correct ==")
    yb = c2("_minority_abandon")
    ctrlb = np.column_stack([c2("n_msg"), c2("_ever_correct")])
    Xib = np.column_stack([c2("n_msg"), c2("_ever_correct"), supp_index])
    Xab = np.column_stack([c2("n_msg"), c2("_ever_correct")] + [c2(k) for k in SIG])
    rb0, rbi, rba = cvr2(ctrlb, yb), cvr2(Xib, yb), cvr2(Xab, yb)
    print(f"  CV-R2 control (n_msg + ever_correct) = {rb0:.3f}")
    print(f"  CV-R2 + suppression INDEX (1 feat)   = {rbi:.3f}   (adds {rbi - rb0:+.3f})")
    print(f"  CV-R2 + all 7 flash fields           = {rba:.3f}   (adds {rba - rb0:+.3f})")

    # DISCRIMINANT VALIDITY: is the suppression signal just "general deliberation
    # competence"? Control for competence proxies (human-annotated reasoning &
    # probing rates + transcript length) and see if the instrument STILL predicts
    # suppression of a correct dissenter.
    print("\n== DISCRIMINANT VALIDITY: PS-specific signal vs general competence ==")
    comp = [c for c in ["reasoning_rate", "probing_rate", "n_msg"] if c in sub[0]]
    C = np.column_stack([c2(c) for c in comp])
    print(f"  competence controls = {comp}")
    # 1) do the competence proxies themselves predict suppressed abandonment?
    for c in comp:
        rc, pc = stats.pearsonr(c2(c), yb)
        print(f"    corr({c:14}, minority_abandon) = {rc:+.3f} (p={pc:.3f})")
    # 2) partial correlations: instrument signal after removing competence
    print("  partial corr with minority_abandon | competence:")
    targets = {"supp_index": supp_index,
               "consensus_cost": c2("consensus_cost"),
               "confident_wrong_dominance": c2("confident_wrong_dominance"),
               "suppression": c2("suppression")}
    for name, x in targets.items():
        r_raw, _ = stats.pearsonr(x, yb)
        r_par, p_par = partial_corr(x, yb, C)
        print(f"    {name:26} raw r={r_raw:+.3f}  ->  partial r={r_par:+.3f} (p={p_par:.4f})")
    # 3) incremental: does the instrument add OVER competence at predicting suppression?
    Xc = C
    Xc_idx = np.column_stack([C, supp_index])
    rc0, rci = cvr2(Xc, yb), cvr2(Xc_idx, yb)
    print(f"  CV-R2 competence only            = {rc0:.3f}")
    print(f"  CV-R2 competence + supp_index    = {rci:.3f}   (instrument adds {rci - rc0:+.3f})")


if __name__ == "__main__":
    main()
