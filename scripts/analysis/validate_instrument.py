"""
Validate the instrument: does the LLM-sim "consensus-formation cost" predict REAL
team outcomes, and does it add INCREMENTAL validity over the raw survey PS score?

Honest structural caveat: real teams here are seeded from a single team-mean PS
(data are team-aggregated), so consensus-cost is ~f(PS)+noise and cannot, by
construction, carry information beyond PS EXCEPT nonlinear/threshold structure
(e.g. convergence failure below a PS threshold). So the test that can still win
is: does a NONLINEAR sim feature (e.g. non-convergence, consensus_turn) predict
the outcome better than LINEAR survey PS?

Run: python3 scripts/analysis/validate_instrument.py [run.jsonl]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "error" in r or r.get("outcomes") is None:
            continue
        rows.append(r)
    return rows


def z(a):
    a = np.asarray(a, float)
    s = a.std()
    return (a - a.mean()) / s if s > 0 else a - a.mean()


def ols_r2(X, y):
    """R^2 of OLS y ~ [1, X...]; X is (n,k)."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"), beta


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "results", "instrument", "real_run.jsonl")
    rows = load(path)
    print(f"file: {os.path.basename(path)}  teams: {len(rows)}")
    if len(rows) < 10:
        print("too few teams for validation yet."); return

    survey = np.array([r["survey_PS"] for r in rows], float)
    turn = np.array([r["consensus_turn"] for r in rows], float)
    noconv = np.array([1.0 if r["consensus_type"] == "NO_CONSENSUS" else 0.0 for r in rows])
    hidden = np.array([r["hidden_rate"] if r["hidden_rate"] is not None else np.nan for r in rows])
    # consensus-formation COST composite (higher = worse safety): more turns,
    # non-convergence, more suppression
    valid = ~np.isnan(hidden)
    cost = z(turn) + z(noconv) + np.where(valid, z(np.nan_to_num(hidden, nan=np.nanmean(hidden))), 0)

    # direction sanity: how does the sim cost relate to PS in THIS run?
    print("\n=== PS -> sim-cost direction (sanity; expect: high PS -> fewer turns, "
          "less non-conv, less hidden) ===")
    print(f"  corr(survey_PS, consensus_turn) = {pearson(survey, turn):+.3f}")
    print(f"  corr(survey_PS, non_convergence)= {pearson(survey, noconv):+.3f}")
    if (~np.isnan(hidden)).sum() > 5:
        hv = ~np.isnan(hidden)
        print(f"  corr(survey_PS, hidden_rate)    = {pearson(survey[hv], hidden[hv]):+.3f}")
    print(f"  non-convergence rate = {noconv.mean():.2f} ; mean turn = {turn.mean():.1f}")

    outcome_keys = ["stakeholder_sat", "morale", "lf_quality", "lf_release_freq", "lf_stakeholder"]
    print(f"\n{'outcome':<16}{'r(survey)':>11}{'r(cost)':>10}{'r(turn)':>9}{'r(noconv)':>11}"
          f"{'R2 survey':>11}{'R2 +cost':>10}{'dR2':>8}")
    for k in outcome_keys:
        y = np.array([r["outcomes"].get(k) for r in rows], float)
        m = ~np.isnan(y)
        if m.sum() < 10:
            print(f"{k:<16} (insufficient)"); continue
        ys, sv, ct, tn, nc = y[m], survey[m], cost[m], turn[m], noconv[m]
        r_survey = pearson(sv, ys)
        r_cost = pearson(ct, ys)
        r_turn = pearson(tn, ys)
        r_noconv = pearson(nc, ys)
        r2_1, _ = ols_r2([sv], ys)
        r2_2, _ = ols_r2([sv, ct], ys)         # incremental over survey
        print(f"{k:<16}{r_survey:>+11.3f}{r_cost:>+10.3f}{r_turn:>+9.3f}{r_noconv:>+11.3f}"
              f"{r2_1:>11.3f}{r2_2:>10.3f}{r2_2-r2_1:>+8.3f}")

    print("\nReading: r(cost) should be NEGATIVE (more cost -> worse outcome).")
    print("dR2 > 0 (and a significant cost coefficient) = incremental validity over the survey.")
    print("If dR2 ~ 0, the sim only re-encodes the scalar PS (expected with team-aggregated input);")
    print("the instrument's real value then needs INDIVIDUAL-level / heterogeneous seeding.")


if __name__ == "__main__":
    main()
