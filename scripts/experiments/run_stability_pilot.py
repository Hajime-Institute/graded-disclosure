"""
Stability pilot: do cheap heuristics (lower temperature, fewer turns/early-turn
measurement) reduce run-to-run NOISE of the suppression metric and sharpen its
PS gradient? Compares baseline vs stabilized, 6 PS-spanning synthetic teams,
3 reps each.

Stability outcome = within-team SD of hidden_rate across reps (lower = better).
Signal outcome     = corr(PS, mean hidden_rate) across teams (want strong negative).

Run: python3 scripts/experiments/run_stability_pilot.py
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_instrument_teams import run_team  # noqa

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = "gemini-3.5-flash"
REPS = 3
CONFIGS = {
    "baseline":   dict(temperature=0.7, max_turns=8),
    "stabilized": dict(temperature=0.3, max_turns=5),
}


def pick_spanning(teams, k=6):
    teams = sorted(teams, key=lambda t: t["true_PS"])
    idx = np.linspace(0, len(teams) - 1, k).round().astype(int)
    return [teams[i] for i in idx]


def main():
    allteams = json.load(open(os.path.join(ROOT, "results", "synth_teams", "synth_teams.json")))
    teams = pick_spanning(allteams, 6)
    print("pilot teams PS:", [t["true_PS"] for t in teams])

    tasks = []
    for cfg_name, cfg in CONFIGS.items():
        for t in teams:
            for rep in range(REPS):
                tasks.append((cfg_name, cfg, t, rep))

    out_dir = os.path.join(ROOT, "results", "stability_pilot")
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    t0 = time.time()

    def work(task):
        cfg_name, cfg, t, rep = task
        try:
            rec, _ = run_team(t, MODEL, cfg["max_turns"], 2, temperature=cfg["temperature"])
            return dict(config=cfg_name, team_id=t["team_id"], true_PS=t["true_PS"], rep=rep,
                        hidden_rate=rec["hidden_rate"], disc_dl=rec["disclosure_rate_dl"],
                        consensus_turn=rec["consensus_turn"], consensus_type=rec["consensus_type"])
        except Exception as e:
            return dict(config=cfg_name, team_id=t["team_id"], rep=rep, error=str(e)[:80])

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            recs.append(r)
            tag = r.get("error") or f"PS={r['true_PS']} hid={r['hidden_rate']} {r['consensus_type']}"
            print(f"[{i+1}/{len(tasks)}] {r['config']} t{r['team_id']} {tag} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(recs, open(os.path.join(out_dir, "pilot.json"), "w"), indent=1)

    # ---- analysis ----
    print("\n" + "=" * 64)
    good = [r for r in recs if "error" not in r and r.get("hidden_rate") is not None]
    for cfg_name in CONFIGS:
        rows = [r for r in good if r["config"] == cfg_name]
        # within-team SD of hidden_rate across reps
        sds, means_by_team = [], {}
        for t in teams:
            vals = [r["hidden_rate"] for r in rows if r["team_id"] == t["team_id"]]
            if len(vals) >= 2:
                sds.append(np.std(vals, ddof=1))
            if vals:
                means_by_team[t["true_PS"]] = np.mean(vals)
        ps = np.array(sorted(means_by_team))
        hid = np.array([means_by_team[p] for p in ps])
        grad = np.corrcoef(ps, hid)[0, 1] if len(ps) > 2 else float("nan")
        print(f"\n[{cfg_name}]  n={len(rows)}")
        print(f"  within-team run-to-run SD of hidden_rate (mean) = {np.mean(sds):.3f}  "
              f"(LOWER = more stable)")
        print(f"  PS gradient corr(PS, mean hidden_rate) = {grad:+.3f}  "
              f"(want strong NEGATIVE)")
        print(f"  mean hidden_rate by PS: " +
              " ".join(f"{p:.1f}:{means_by_team[p]:.2f}" for p in ps))
    print("\nVerdict: stabilized should show LOWER within-team SD and an equal/stronger")
    print("negative PS gradient. If so, the heuristics fixed a 'broken ruler'.")


if __name__ == "__main__":
    main()
