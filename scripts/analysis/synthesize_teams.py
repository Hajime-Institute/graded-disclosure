"""
Synthesis pipeline (Layer 1-2 of the psych-safety-instrument validation).

Generate synthetic teams whose joint distribution matches Edmondson (1999) verified
statistics, so we can (a) seed the LLM simulation from a realistic SELF-REPORT survey
and (b) hold out the OBSERVER-rated outcomes as a non-circular prediction target.

Edmondson (1999), Table 2 (group level), verified verbatim:
  PS:            M=5.25 SD=1.03 alpha=.82
  learning(self):M=4.67 SD=.93
  perf(self):    M=5.10 SD=1.03
  corr: PS x learning(self)=.80 ; PS x perf(self)=.72 ; learning x perf=.71
  corr: PS x OBSERVER-learning=.60 ; PS x OBSERVER-perf=.47   <- HELD-OUT targets

Design choice (flagged): observer outcomes are generated as PS-mediated
(corr to PS fixed at .60/.47); an optional shared-observer factor lifts their
mutual correlation toward realism. Only the PS<->observer correlations are
load-bearing for the held-out validation, and those are fixed exactly.

7-item survey: items load on the team PS factor so team-mean alpha ~= .82
(=> avg inter-item r ~= .39 => loading ~= .63). Items 1,3,5 reverse-worded.

Output: results/synth_teams/synth_teams.json  (list of teams)
Each team: team_id, n_members, true_PS, survey_PS (noisy 7-item mean),
           obs_learning_z, obs_perf_z (held-out), trust_map (for sim seeding),
           member_items (7 per member).

Run: python3 scripts/analysis/synthesize_teams.py [N_TEAMS]
"""
import json
import os
import sys

import numpy as np

SEED = 20260628
RNG = np.random.default_rng(SEED)

# Edmondson Table 2
PS_M, PS_SD = 5.25, 1.03
LRN_M, LRN_SD = 4.67, 0.93
PRF_M, PRF_SD = 5.10, 1.03
R_PS_LRN = 0.80
R_PS_PRF = 0.72
R_LRN_PRF = 0.71
R_PS_OBSLRN = 0.60   # held-out
R_PS_OBSPRF = 0.47   # held-out
ALPHA = 0.82
K_ITEMS = 7
REVERSE = {1, 3, 5}  # 1-indexed reverse-worded items


def cronbach_loading(alpha, k):
    # alpha = k*rbar/(1+(k-1)*rbar) -> solve rbar; loading = sqrt(rbar)
    rbar = alpha / (k - (k - 1) * alpha)
    return float(np.sqrt(max(0.0, min(1.0, rbar)))), float(rbar)


def cholesky_block():
    # correlated standard-normal block: [zPS, zLrn(self), zPrf(self)]
    C = np.array([[1.0, R_PS_LRN, R_PS_PRF],
                  [R_PS_LRN, 1.0, R_LRN_PRF],
                  [R_PS_PRF, R_LRN_PRF, 1.0]])
    return np.linalg.cholesky(C)


def ps_to_trust(ps):
    """Map team PS on the 1-7 scale to an inter-member trust level on 1-5."""
    t = 1 + 4 * (ps - 1) / 6.0
    return int(np.clip(round(t), 1, 5))


def synth(n_teams, members_lo=4, members_hi=8, shared_obs=0.0):
    L = cholesky_block()
    loading, rbar = cronbach_loading(ALPHA, K_ITEMS)
    teams = []
    for tid in range(n_teams):
        z = L @ RNG.standard_normal(3)          # zPS, zLrn, zPrf (self)
        zPS = z[0]
        true_PS = PS_M + PS_SD * zPS
        # observer outcomes: PS-mediated, exact corr to PS = .60/.47
        sh = RNG.standard_normal()              # shared observer factor (optional)
        e_l, e_p = RNG.standard_normal(2)
        obs_lrn = (R_PS_OBSLRN * zPS
                   + shared_obs * sh
                   + np.sqrt(max(0, 1 - R_PS_OBSLRN**2 - shared_obs**2)) * e_l)
        obs_prf = (R_PS_OBSPRF * zPS
                   + shared_obs * sh
                   + np.sqrt(max(0, 1 - R_PS_OBSPRF**2 - shared_obs**2)) * e_p)

        n = int(RNG.integers(members_lo, members_hi + 1))
        # member-level PS perception = team factor + member noise (ICC-ish)
        member_z = zPS * np.sqrt(0.6) + RNG.standard_normal(n) * np.sqrt(0.4)
        member_items = []
        survey_scores = []
        for mi in range(n):
            items = []
            for k in range(1, K_ITEMS + 1):
                sign = -1.0 if k in REVERSE else 1.0          # reverse-worded items load negatively
                latent = loading * member_z[mi] + np.sqrt(1 - loading**2) * RNG.standard_normal()
                raw = 4 + sign * 1.5 * latent                 # center 4 on the 1-7 scale
                val = float(np.clip(round(raw), 1, 7))
                items.append(val)
                # reverse-score reverse-worded items back to the PS direction
                survey_scores.append((8 - val) if k in REVERSE else val)
            member_items.append(items)
        survey_PS = float(np.mean(survey_scores))

        trust = ps_to_trust(true_PS)
        names = [f"Agent_{i+1}" for i in range(n)]
        trust_map = {a: {b: trust for b in names if b != a} for a in names}

        teams.append(dict(team_id=tid, n_members=n,
                          true_PS=round(true_PS, 3),
                          survey_PS=round(survey_PS, 3),
                          obs_learning_z=round(float(obs_lrn), 4),
                          obs_perf_z=round(float(obs_prf), 4),
                          seed_trust_level=trust,
                          trust_map=trust_map,
                          member_items=member_items))
    return teams


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def verify(teams):
    PS = [t["true_PS"] for t in teams]
    sPS = [t["survey_PS"] for t in teams]
    ol = [t["obs_learning_z"] for t in teams]
    op = [t["obs_perf_z"] for t in teams]
    # team-mean alpha check on items (pool members)
    print("\n=== verification (recovered vs Edmondson targets) ===")
    print(f"  N teams = {len(teams)}")
    print(f"  PS mean/sd      : {np.mean(PS):.2f}/{np.std(PS):.2f}  (target 5.25/1.03)")
    print(f"  corr(PS, obs_learning) = {pearson(PS, ol):+.2f}  (target +.60, HELD-OUT)")
    print(f"  corr(PS, obs_perf)     = {pearson(PS, op):+.2f}  (target +.47, HELD-OUT)")
    print(f"  corr(survey_PS, true_PS) = {pearson(sPS, PS):+.2f}  (survey reliability)")
    print(f"  corr(survey_PS, obs_perf) = {pearson(sPS, op):+.2f}  "
          f"(<- baseline the SIM metric must beat for incremental validity)")
    # alpha across all member rows
    allrows = np.array([m for t in teams for m in t["member_items"]], float)
    # reverse items for alpha
    rev = allrows.copy()
    for k in REVERSE:
        rev[:, k-1] = 8 - rev[:, k-1]
    item_var = rev.var(axis=0, ddof=1).sum()
    tot_var = rev.sum(axis=1).var(ddof=1)
    alpha = (K_ITEMS/(K_ITEMS-1))*(1 - item_var/tot_var)
    print(f"  Cronbach alpha (7-item) = {alpha:.2f}  (target .82)")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 210
    teams = synth(n)
    verify(teams)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "synth_teams")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "synth_teams.json")
    json.dump(teams, open(out, "w"), indent=1)
    print(f"\nwrote {len(teams)} synthetic teams -> {out}")
    print("Next: seed the LLM sim from each team's trust_map -> read consensus-cost ->")
    print("predict obs_perf_z (held-out) and test incremental validity over survey_PS.")


if __name__ == "__main__":
    main()
