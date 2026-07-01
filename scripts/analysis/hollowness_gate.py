"""
HOLLOWNESS GATE (no LLM, seconds). Necessary-condition test for a NON-HOLLOW,
survey-SEEDED simulation on the REAL Verwijs&Russo data (n=1193 teams).

Logic: a simulation seeded from the PS survey can only beat the PS scalar at
predicting team OUTCOMES if SUB-SCALAR survey structure -- the 5 PS items, or
their dispersion/profile -- carries outcome signal that the MEAN throws away.
If it does not, NO sim seeded from this survey (LLM included) can be non-hollow
(garbage-in / data-processing inequality). Judged by repeated k-fold
CROSS-VALIDATED R^2 (out-of-sample; in-sample R^2 always rises with more
predictors) plus an in-sample nested F-test.

  GO    = item / dispersion structure adds out-of-sample R^2 over the mean
          -> a survey-seeded sim has real structure to exploit.
  NO-GO = the mean already captures all outcome-relevant PS info
          -> survey-seeded sim is structurally doomed; only Route C
             (measure consensus-cost from real transcripts) can be non-hollow.
"""
import os
import numpy as np
import pyreadstat
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAV = os.path.join(ROOT, "data", "real_validation", "verwijs_russo",
                   "Data", "6. Aggregated (With Factor Scores).sav")

df, meta = pyreadstat.read_sav(SAV)
PS = [f"ContinuousImprovementPS{i}" for i in range(1, 6)]
df["PS_mean"] = df[PS].mean(axis=1)
df["PS_var"] = df[PS].var(axis=1)
df["PS_min"] = df[PS].min(axis=1)
df["PS_range"] = df[PS].max(axis=1) - df[PS].min(axis=1)

# composite outcomes (mean of items) + factor-score outcomes
df["Stakeholder happiness"] = df[[f"OutcomesSH{i}" for i in range(1, 5)]].mean(axis=1)
df["Team morale"] = df[[f"OutcomesTM{i}" for i in range(1, 4)]].mean(axis=1)
TARGETS = ["Stakeholder happiness", "Team morale",
           "LFStakeholderHappiness", "LFQuality", "LFReleaseFrequency"]


def _ols_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ beta


def cvr2(X, y, n_splits=5, n_repeats=10, seed=7):
    """Pooled out-of-fold R^2, averaged over repeats (out-of-sample)."""
    X = np.asarray(X, float)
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


def nested_F(y, Xs, Xf):
    def rss(X):
        X1 = np.column_stack([np.ones(len(X)), X])
        b, *_ = np.linalg.lstsq(X1, y, rcond=None)
        r = y - X1 @ b
        return float(r @ r)
    rss_s, rss_f = rss(Xs), rss(Xf)
    n, ps, pf = len(y), Xs.shape[1], Xf.shape[1]
    df1, df2 = pf - ps, n - pf - 1
    F = ((rss_s - rss_f) / df1) / (rss_f / df2)
    return F, float(1 - stats.f.cdf(F, df1, df2))


print(f"n teams (raw) = {len(df)}\n")
hdr = f"{'outcome':24} {'CV-R2 mean':>10} {'CV-R2 items':>11} {'CV-R2 disp':>10} {'dCV items':>10} {'dCV disp':>9} {'F p(items)':>11}"
print(hdr)
print("-" * len(hdr))
go = []
for t in TARGETS:
    sub = df[PS + [t, "PS_mean", "PS_var", "PS_min", "PS_range"]].dropna()
    y = sub[t].values
    Xmean = sub[["PS_mean"]].values
    Xitems = sub[PS].values
    Xdisp = sub[["PS_mean", "PS_var", "PS_min", "PS_range"]].values
    r0, r1, r2 = cvr2(Xmean, y), cvr2(Xitems, y), cvr2(Xdisp, y)
    _, p = nested_F(y, Xmean, Xitems)
    print(f"{t[:24]:24} {r0:10.3f} {r1:11.3f} {r2:10.3f} {r1-r0:+10.3f} {r2-r0:+9.3f} {p:11.4f}")
    go.append((r1 - r0 > 0.005) or (r2 - r0 > 0.005))

print("\nVERDICT:",
      "GO -- sub-scalar structure adds out-of-sample signal on >=1 outcome."
      if any(go) else
      "NO-GO -- the PS mean already captures all outcome-relevant PS info.\n"
      "        A survey-seeded simulation cannot be non-hollow on this data.")
