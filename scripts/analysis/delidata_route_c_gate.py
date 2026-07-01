"""
ROUTE-C GATE (no LLM, seconds). Mirror image of the survey hollowness gate,
but for BEHAVIOR. On real human deliberations (DeliData, 500 groups, Wason
task with OBJECTIVE ground truth), does the *deliberation behavior* carry
outcome signal beyond the starting point?

We use DeliData's independent HUMAN annotations of behavior (Probing,
Reasoning, Agree, Disagree, consider_opposite) -- never the outcome -- and ask
whether they predict the OBJECTIVE deliberation result (final team_performance,
controlling for the pre-deliberation starting performance).

  GO    = behavior adds out-of-sample R^2 over the starting performance
          -> a behavioral consensus-cost instrument can be NON-HOLLOW here;
             the LLM's job becomes reading this signal from raw text.
  NO-GO = behavior is noise w.r.t. outcome -> even Route C is hollow.

Also tests the psychological-safety MECHANISM directly: does surfacing dissent
(probing / disagree / consider_opposite) help, and premature agreement
(conformity) hurt?
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FILES = sorted(glob.glob(os.path.join(ROOT, "data", "real_validation", "delidata_hf", "*.tsv")))


def _ols_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


def cvr2(X, y, n_splits=5, n_repeats=10, seed=7):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    r2s = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        folds = np.array_split(rng.permutation(n), n_splits)
        oof = np.full(n, np.nan)
        for k in range(n_splits):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
            oof[te] = _ols_predict(X[tr], y[tr], X[te])
        ss_res = np.sum((y - oof) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot)
    return float(np.mean(r2s))


rows = []
for f in FILES:
    d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    tp = pd.to_numeric(d["team_performance"], errors="coerce")
    init = tp[d["message_type"] == "INITIAL"]
    init_perf = float(init.iloc[0]) if len(init) else float(tp.dropna().iloc[0])
    final_perf = float(tp.dropna().iloc[-1])
    msg = d[d["message_type"] == "MESSAGE"]
    nmsg = max(len(msg), 1)
    at = msg["annotation_type"].astype(str)
    tg = msg["annotation_target"].astype(str)
    ad = msg["annotation_additional"].astype(str)
    rows.append(dict(
        group=os.path.basename(f)[:8],
        init_perf=init_perf, final_perf=final_perf, net=final_perf - init_perf,
        n_msg=nmsg,
        probing_rate=(at == "Probing").sum() / nmsg,
        reasoning_rate=(tg == "Reasoning").sum() / nmsg,
        agree_rate=(tg == "Agree").sum() / nmsg,
        disagree_rate=(tg == "Disagree").sum() / nmsg,
        solution_rate=(tg == "Solution").sum() / nmsg,
        consider_opp_rate=ad.str.contains("consider_opposite").sum() / nmsg,
    ))
df = pd.DataFrame(rows)
print(f"n groups = {len(df)}   mean net deliberation change = {df.net.mean():+.3f}  "
      f"(improved {(df.net>0).mean():.0%}, worsened {(df.net<0).mean():.0%})\n")

BEH = ["probing_rate", "reasoning_rate", "disagree_rate", "agree_rate",
       "solution_rate", "consider_opp_rate"]

print("== PS mechanism: corr(behavior, net deliberation change) ==")
for b in BEH:
    r, p = stats.pearsonr(df[b], df.net)
    flag = "  <-- surfacing dissent helps" if (b in ("probing_rate", "disagree_rate", "consider_opp_rate") and r > 0) else (
        "  <-- conformity hurts" if (b == "agree_rate" and r < 0) else "")
    print(f"  {b:20} r={r:+.3f}  p={p:.4f}{flag}")

print("\n== GATE: does behavior predict OBJECTIVE final performance beyond the start? ==")
y = df.final_perf.values
base = df[["init_perf"]].values
full = df[["init_perf"] + BEH].values
r_base = cvr2(base, y)
r_full = cvr2(full, y)
print(f"  CV-R2  final ~ start only          = {r_base:.3f}")
print(f"  CV-R2  final ~ start + behavior     = {r_full:.3f}")
print(f"  dCV-R2 (behavior adds)             = {r_full - r_base:+.3f}")

# also: predict the deliberation CHANGE itself from behavior (start is controlled out)
r_net = cvr2(df[BEH].values, df.net.values)
print(f"  CV-R2  net change ~ behavior only   = {r_net:.3f}")

print("\nVERDICT:",
      "GO -- deliberation behavior carries objective-outcome signal beyond the\n"
      "      starting point. A behavioral consensus-cost instrument can be NON-HOLLOW.\n"
      "      Next: have Flash 3.5 read this signal from raw transcript text."
      if (r_full - r_base > 0.01 or r_net > 0.01) else
      "NO-GO -- behavior is noise w.r.t. objective outcome here.")
