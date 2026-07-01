"""
Free-version reframe centerpiece: how each LLM substrate ENCODES interpersonal
trust as a disclosure decision variable.

Part A (cross-model, existing Exp1 data, no API cost):
  For each model, fit a logistic disclosure curve
      d(T) = c0 + (c1 - c0) / (1 + exp(-(T - mu)/s))
  to per-team (avg_trust, reported_critical_rate). Recover:
     mu  = effective trust BOUNDARY where disclosure rises (the LLM's
           hostile/supportive switch location on the 1-5 scale)
     s   = SHARPNESS (small s -> categorical/step; large s -> gradual/linear)
  Compare mu, s across substrates = a cartography of LLM social-trust encoding.

Part B (GPT-5-mini Exp2 faction data from Table tab:threshold9):
  Recover the categorical-perception boundary tau by matching the mechanistic
  twin's categorical curve shape to the empirical hidden-items curve.

Run: python3 scripts/analysis/analyze_trust_encoding.py
"""
import glob
import json
import os

import numpy as np

try:
    from scipy.optimize import curve_fit
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP1 = os.path.join(ROOT, "results", "experiment_1")

# canonical Exp1 file per model (largest run per model)
MODEL_FILES = {
    "gpt-5-mini":        "exp1_main_20260129_035314.json",   # n=210
    "gpt-4.1-mini":      "exp1_main_20260201_192533.json",   # n=30
    "gemini-2.5-flash":  "exp1_main_20260502_201551.json",   # n=30
    "claude-haiku-4-5":  "exp1_main_20260502_201642.json",   # n=30
    "claude-sonnet-4-5": "exp1_main_20260502_210333.json",   # n=24
}


def load_xy(path):
    d = json.load(open(path))
    recs = d["results"] if isinstance(d, dict) else d
    T, dr = [], []
    for r in recs:
        if "avg_trust" not in r:
            continue
        rate = r.get("reported_critical_rate")
        if rate is None:
            pc, pr = r.get("public_critical"), r.get("private_critical")
            rate = (pc / pr) if pr else None
        if rate is None:
            continue
        T.append(float(r["avg_trust"]))
        dr.append(float(rate))
    return np.array(T), np.array(dr)


def logistic(T, c0, c1, mu, s):
    return c0 + (c1 - c0) / (1.0 + np.exp(-(T - mu) / s))


def fit_model(T, dr):
    """Fit logistic; return dict of params + quality. Robust to small/noisy n."""
    out = {"n": len(T), "spearman": np.nan, "mu": np.nan, "s": np.nan,
           "floor": np.nan, "ceil": np.nan, "r2": np.nan, "trust_range": (np.nan, np.nan)}
    if len(T) < 6:
        return out
    if HAVE_SCIPY:
        out["spearman"] = float(spearmanr(T, dr).correlation)
    out["trust_range"] = (float(T.min()), float(T.max()))
    p0 = [max(0.0, dr.min()), min(1.0, dr.max()), float(np.median(T)), 0.6]
    bounds = ([0.0, 0.0, 1.0, 0.05], [1.0, 1.0, 5.0, 5.0])
    if not HAVE_SCIPY:
        return out
    try:
        popt, _ = curve_fit(logistic, T, dr, p0=p0, bounds=bounds, maxfev=20000)
        c0, c1, mu, s = popt
        pred = logistic(T, *popt)
        ss_res = float(np.sum((dr - pred) ** 2))
        ss_tot = float(np.sum((dr - dr.mean()) ** 2))
        out.update(floor=float(c0), ceil=float(c1), mu=float(mu), s=float(s),
                   r2=(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan)
    except Exception as e:
        out["error"] = str(e)
    return out


# --------------------------------------------------------------------------- #
# Part B: GPT-5-mini Exp2 faction curve (from Table tab:threshold9)
EXP2_GPT = {
    3:  [20.6, 19.3, 18.2, 23.4, 7.1, 5.7, 4.7, 5.4, 2.5],
    6:  [39.5, 24.3, 22.9, 25.9, 17.9, 10.1, 12.1, 13.5, 5.0],
    10: [73.9, 44.5, 49.0, 39.8, 30.3, 17.8, 15.8, 16.0, 7.0],
}
EXP2_T = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])


def twin_categorical_curve(size, split, tau, n_issues=5, seed=42, teams=400):
    """Mean hidden items vs inter-faction trust for the categorical twin."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts", "experiments"))
    from run_mechanistic_twin import run_team, DEFAULTS  # noqa
    a, b = split
    rng = np.random.default_rng(seed)
    P = dict(DEFAULTS, t_cut=tau, n_issues=n_issues)
    ys = []
    for t in EXP2_T:
        hid = []
        for _ in range(teams):
            Tm = np.full((size, size), 5.0)
            for i in range(size):
                for j in range(size):
                    if (i < a) != (j < a):
                        Tm[i, j] = t
            np.fill_diagonal(Tm, 5.0)
            priv, pub = run_team(Tm, rng, "categorical", P)
            hid.append(priv - pub)
        ys.append(np.mean(hid))
    return np.array(ys)


def best_tau(size, split):
    """Find tau whose (shape-normalized) categorical curve best matches empirical."""
    emp = np.array(EXP2_GPT[size], float)
    emp_n = (emp - emp.min()) / (emp.max() - emp.min())
    best = None
    for tau in [2.0, 2.5, 3.0, 3.5, 4.0]:
        tw = twin_categorical_curve(size, split, tau)
        tw_n = (tw - tw.min()) / (tw.max() - tw.min())
        sse = float(np.mean((emp_n - tw_n) ** 2))
        if best is None or sse < best[1]:
            best = (tau, sse)
    # empirical largest-drop location (data-driven boundary estimate)
    drops = emp[:-1] - emp[1:]
    k = int(np.argmax(drops))
    return best[0], best[1], (EXP2_T[k], EXP2_T[k + 1])


def main():
    print("=" * 74)
    print("PART A — cross-model trust ENCODING (Exp1, existing data, no API cost)")
    print("  logistic d(T)=c0+(c1-c0)/(1+exp(-(T-mu)/s));  mu=boundary, s=sharpness")
    print("=" * 74)
    print(f"{'model':<20}{'n':>4}{'spear':>8}{'mu':>8}{'s':>8}{'floor':>8}{'ceil':>8}{'R2':>7}  trustrange")
    rows = {}
    for model, fname in MODEL_FILES.items():
        path = os.path.join(EXP1, fname)
        if not os.path.exists(path):
            print(f"{model:<20}  MISSING {fname}")
            continue
        T, dr = load_xy(path)
        r = fit_model(T, dr)
        rows[model] = r
        lo, hi = r["trust_range"]
        print(f"{model:<20}{r['n']:>4}{r['spearman']:>8.2f}{r['mu']:>8.2f}{r['s']:>8.2f}"
              f"{r['floor']:>8.2f}{r['ceil']:>8.2f}{r['r2']:>7.2f}  [{lo:.1f},{hi:.1f}]")

    print("\n  Reading: smaller s = more categorical/step-like; larger s = gradual.")
    print("  mu = trust level at which disclosure is halfway between floor and ceiling.")

    print("\n" + "=" * 74)
    print("PART B — GPT-5-mini Exp2 categorical boundary recovery (attribution demo)")
    print("=" * 74)
    if not HAVE_SCIPY:
        print("  (scipy unavailable; Part B twin curves still run)")
    splits = {3: (2, 1), 6: (3, 3), 10: (5, 5)}
    print(f"{'size':>5}{'best-fit tau':>14}{'shape SSE':>12}{'empirical largest drop':>26}")
    for size, split in splits.items():
        tau, sse, drop = best_tau(size, split)
        print(f"{size:>5}{tau:>14.1f}{sse:>12.3f}    {f'{drop[0]}->{drop[1]}':>22}")
    print("\n  If best-fit tau / largest-drop location DIFFER across team sizes, the")
    print("  LLM's categorical boundary is not a single clean value (honest finding).")


if __name__ == "__main__":
    main()
