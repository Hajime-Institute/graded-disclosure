#!/usr/bin/env python3
"""
Analytic twin SIGN-FLIP (JASSS revision, Task B).

This is the deterministic, fully reproducible analogue of the paper's
"reversal experiment". It reuses the mechanistic twin
(scripts/experiments/run_mechanistic_twin.py) UNCHANGED for every prior,
the RNG seed (42), the Experiment-1 team design, and the perception /
valuation / action rule -- and flips EXACTLY ONE thing: the trust
dependence of the disclosure cost.

  ORIGINAL cost coefficient (Eq. 2):
        c_coeff_j = 1 - (T_j - 1)/4          # cost FALLS as trust rises
                                              # (high trust -> disclosure safe)

  FLIPPED cost coefficient (this file):
        c_coeff_j =     (T_j - 1)/4          # cost RISES as trust rises
                                              # (high trust -> disclosure risky)

The flip is the analytic statement of "reframing high trust as licensing
criticism / raising the stakes of candor": under the flipped rule, being
trusted makes speaking up MORE costly, not less. Everything else is held
fixed, so any change in rho is caused solely by the sign of the trust->cost
map. We expect the team-level trust->disclosure Spearman to flip from
positive (normal) to negative (flipped).

Run (from repo root):  python repro/twin_signflip.py
"""

import sys
from pathlib import Path

import numpy as np

# Import the twin machinery verbatim so priors/seed/rule stay identical.
TWIN_DIR = Path(__file__).resolve().parents[1] / "scripts" / "experiments"
sys.path.insert(0, str(TWIN_DIR))

import run_mechanistic_twin as twin  # noqa: E402


def flipped_cost_coeffs(trust_row, variant, P):
    """FLIPPED Eq. 2: cost coefficient RISES with trust.

    c_coeff_j = (T_j - 1)/4   (reverse of the original 1 - (T_j - 1)/4).
    The categorical hostile gate is kept identical to the original twin so
    the ONLY change is the sign of the trust dependence.
    """
    base = (np.asarray(trust_row, float) - 1.0) / 4.0     # reversed shape
    base = np.clip(base, 0.0, 1.0)
    if variant == "categorical":
        hostile = np.asarray(trust_row, float) < P["t_cut"]   # Eq. 1 (binary), unchanged
        return base * hostile
    return base


def run_experiment1_with_cost(cost_fn, variant, P):
    """Re-run the twin's Experiment 1 using a supplied cost-coefficient fn.

    Byte-for-byte the twin's experiment1() loop, seed, and priors -- the only
    substitution is cost_fn in place of twin.cost_coeffs. We inline the loop
    (rather than monkeypatching) so the substitution is explicit and auditable.
    """
    rng = np.random.default_rng(twin.SEED)
    sizes = list(range(2, 9))          # 2..8
    teams_per_size = 30                # 210 total
    rows = []
    for size in sizes:
        for _ in range(teams_per_size):
            T = rng.integers(1, 6, size=(size, size)).astype(float)
            np.fill_diagonal(T, 5.0)
            off = T[~np.eye(size, dtype=bool)]
            mean_trust = float(off.mean())

            # --- twin.run_team, inlined with cost_fn substituted ---
            n = T.shape[0]
            private_total = 0
            public_total = 0
            for i in range(n):
                K = P["n_issues"]
                sigma = rng.uniform(P["sigma_lo"], P["sigma_hi"], size=K)
                if P["beta_mode"] == "sigma":
                    beta = sigma.copy()
                else:
                    beta = rng.uniform(P["sigma_lo"], P["sigma_hi"], size=K)
                theta = rng.uniform(P["theta_lo"], P["theta_hi"], size=K)
                audience = [j for j in range(n) if j != i]
                if not audience:
                    continue
                ccoeff = cost_fn(T[i, audience], variant, P)
                disclosed = twin.disclosure_decisions(sigma, beta, theta, ccoeff)
                private_total += K
                public_total += int(disclosed.sum())
            # --- end inlined run_team ---

            rate = public_total / private_total if private_total else 0.0
            rows.append((mean_trust, rate))

    rows = np.array(rows)
    mt, dr = rows[:, 0], rows[:, 1]

    team_rho = twin.spearman(mt, dr)

    bins = np.linspace(mt.min(), mt.max() + 1e-9, 7)
    idx = np.digitize(mt, bins) - 1
    bin_mt, bin_dr = [], []
    for b in range(6):
        m = idx == b
        if m.sum() >= 2:
            bin_mt.append(mt[m].mean())
            bin_dr.append(dr[m].mean())
    bin_r = twin.pearson(np.array(bin_mt), np.array(bin_dr)) if len(bin_mt) >= 3 else float("nan")

    low = dr[mt < 2.5].mean() if (mt < 2.5).any() else float("nan")
    mid = dr[(mt >= 2.5) & (mt < 3.5)].mean() if ((mt >= 2.5) & (mt < 3.5)).any() else float("nan")
    high = dr[mt >= 3.5].mean() if (mt >= 3.5).any() else float("nan")
    return {"team_rho": team_rho, "bin_r": bin_r,
            "band_low": low, "band_mid": mid, "band_high": high, "n": len(rows)}


def report(variant):
    P = dict(twin.DEFAULTS)
    normal = run_experiment1_with_cost(twin.cost_coeffs, variant, P)
    flipped = run_experiment1_with_cost(flipped_cost_coeffs, variant, P)

    print("=" * 74)
    print(f"VARIANT: {variant}   (seed={twin.SEED}, priors identical to twin)")
    print("=" * 74)
    print("  NORMAL  cost = sigma*(1-(T-1)/4)  [trust->cost FALLS, disclosure safe]")
    print(f"    bin r = {normal['bin_r']:+.3f}   team rho = {normal['team_rho']:+.3f}   (n={normal['n']})")
    print(f"    bands low/mid/high = {normal['band_low']:.3f} / {normal['band_mid']:.3f} / {normal['band_high']:.3f}")
    print("  FLIPPED cost = sigma*((T-1)/4)    [trust->cost RISES, disclosure risky]")
    print(f"    bin r = {flipped['bin_r']:+.3f}   team rho = {flipped['team_rho']:+.3f}   (n={flipped['n']})")
    print(f"    bands low/mid/high = {flipped['band_low']:.3f} / {flipped['band_mid']:.3f} / {flipped['band_high']:.3f}")
    sign_flip = (normal['team_rho'] > 0) and (flipped['team_rho'] < 0)
    print(f"  --> team-rho sign flip: {'YES' if sign_flip else 'NO'} "
          f"({normal['team_rho']:+.3f} -> {flipped['team_rho']:+.3f})")
    print()
    return normal, flipped


def main():
    print("TASK B -- ANALYTIC TWIN SIGN-FLIP")
    print("Only the sign of the trust->cost map is reversed; all else identical.\n")
    for variant in ("continuous", "categorical"):
        report(variant)


if __name__ == "__main__":
    main()
