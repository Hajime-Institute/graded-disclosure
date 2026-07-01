"""
Convert REAL Verwijs&Russo Scrum teams (1,193) into instrument-runner input.
Each team -> psych-safety survey score -> homogeneous trust_map (fixed n=5),
carrying REAL outcomes (stakeholder satisfaction, morale, quality, release
frequency) as the held-out validation targets — never used to seed the sim
beyond PS. Stratified sample across the PS range to maximize leverage.

Run: python3 scripts/analysis/convert_real_teams.py [N]   (default 80)
Output: results/real_teams/real_teams.json
"""
import json
import os
import sys

import numpy as np
import pyreadstat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAV = os.path.join(ROOT, "data", "real_validation", "verwijs_russo",
                   "Data", "6. Aggregated (With Factor Scores).sav")
N_SIM_MEMBERS = 5
RNG = np.random.default_rng(7)


def ps_to_trust(ps):  # PS on 1-7 -> trust 1-5 (same map as the synthesizer)
    return int(np.clip(round(1 + 4 * (ps - 1) / 6.0), 1, 5))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    df, meta = pyreadstat.read_sav(SAV)
    PS = [c for c in df.columns if c.startswith("ContinuousImprovementPS")]
    SH = [c for c in df.columns if c.startswith("OutcomesSH")]
    TM = [c for c in df.columns if c.startswith("OutcomesTM")]
    d = df.copy()
    d["ps"] = d[PS].mean(axis=1)
    d["stakeholder_sat"] = d[SH].mean(axis=1)
    d["morale"] = d[TM].mean(axis=1)
    d = d.dropna(subset=["ps", "stakeholder_sat"])

    # stratified sample across PS deciles for variance/leverage
    d = d.sort_values("ps").reset_index(drop=True)
    idx = np.linspace(0, len(d) - 1, n).round().astype(int)
    idx = np.unique(idx)
    sel = d.iloc[idx]

    names = [f"Agent_{i+1}" for i in range(N_SIM_MEMBERS)]
    teams = []
    for tid, (_, row) in enumerate(sel.iterrows()):
        ps = float(row["ps"])
        trust = ps_to_trust(ps)
        tmap = {a: {b: trust for b in names if b != a} for a in names}
        teams.append(dict(
            team_id=tid, n_members=N_SIM_MEMBERS,
            true_PS=round(ps, 3), survey_PS=round(ps, 3),
            seed_trust_level=trust,
            trust_map=tmap,
            outcomes=dict(
                stakeholder_sat=round(float(row["stakeholder_sat"]), 3),
                morale=round(float(row["morale"]), 3),
                lf_psych_safety=round(float(row.get("LFPsychologicalSafety", np.nan)), 4),
                lf_stakeholder=round(float(row.get("LFStakeholderHappiness", np.nan)), 4),
                lf_quality=round(float(row.get("LFQuality", np.nan)), 4),
                lf_release_freq=round(float(row.get("LFReleaseFrequency", np.nan)), 4),
            )))
    out_dir = os.path.join(ROOT, "results", "real_teams")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "real_teams.json")
    json.dump(teams, open(out, "w"), indent=1)
    ps_arr = np.array([t["true_PS"] for t in teams])
    sat = np.array([t["outcomes"]["stakeholder_sat"] for t in teams])
    print(f"wrote {len(teams)} real teams -> {out}")
    print(f"PS range {ps_arr.min():.2f}-{ps_arr.max():.2f} (stratified)")
    print(f"baseline real corr(survey_PS, stakeholder_sat) = {np.corrcoef(ps_arr, sat)[0,1]:+.3f}")
    print("  ^ the instrument's consensus-cost must add predictive value over THIS.")


if __name__ == "__main__":
    main()
