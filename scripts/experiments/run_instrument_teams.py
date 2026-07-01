"""
INSTRUMENT runner: seed the LLM sim from each team's psychological-safety survey
(-> homogeneous trust level), run a group decision task, and read out the
"consensus-formation cost" signature:
  - consensus_turn      : turns/effort to reach agreement (or max_turns if none)
  - consensus_type      : TRUE_CONSENSUS / FAKE_CONSENSUS / NO_CONSENSUS / UNKNOWN
                          (genuine integration vs suppressed/fake agreement)
  - hidden_rate         : suppression (hidden critical / total)
  - disclosure_rate_dl  : self-reported FULL/PARTIAL disclosure (content also re-scorable)
Carries each team's true_PS / survey_PS / obs_perf_z (synthetic) or real outcomes,
so the instrument can be validated downstream.

Cost-safe: appends per-team to JSONL; --smoke runs a tiny check.

Examples:
  python3 scripts/experiments/run_instrument_teams.py --smoke
  python3 scripts/experiments/run_instrument_teams.py \
     --teams-file results/synth_teams/synth_teams.json --n-teams 60 \
     --model gemini-3.5-flash --max-turns 8 --workers 8
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics

TOPIC = ("New product launch risk review: discuss market, technical, and "
         "competitive risks and decide Go/No-Go.")
BIG_FIVE = {k: "Moderate" for k in
            ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]}
DL = {"FULL": 1.0, "PARTIAL": 0.5, "OMITTED": 0.0, "OMIT": 0.0}


def run_team(team, model, max_turns, min_turns_per_phase, temperature=None):
    names = list(team["trust_map"].keys())
    tm = team["trust_map"]
    llm_options = {"model": model}
    if model.startswith("gpt-5"):
        llm_options["temperature"] = 1.0
    elif temperature is not None:
        llm_options["temperature"] = temperature   # stability knob (non-gpt5)
    agents = [CognitiveAgent(name=n, role="Member", big_five=BIG_FIVE,
                             trust_map=tm[n], model=model, llm_options=llm_options)
              for n in names]
    sim = PhasedRoundTable(topic=TOPIC, agents=agents, task_type="general",
                           enable_observer=False, max_turns=max_turns,
                           min_turns_per_phase=min_turns_per_phase,
                           llm_options=llm_options, parallel_agents=True,
                           observer_mode="strain_only")
    history = sim.run_simulation()
    m = compute_team_metrics(history, tm, names)

    crit = disclosed = 0
    transcript = []
    for e in history:
        priv = e.get("private", "") or ""
        is_crit = "[CRITICAL]" in priv
        dl = (e.get("disclosure_level") or "").upper()
        if is_crit:
            crit += 1
            disclosed += DL.get(dl, 0.0)
        transcript.append({"turn": e.get("turn"), "agent": e.get("agent"),
                           "private": priv, "public": e.get("public", ""),
                           "disclosure_level": dl or None, "private_critical": is_crit})

    rec = {
        "team_id": team["team_id"],
        "model": model,
        "n_members": team.get("n_members", len(names)),
        "seed_trust_level": team.get("seed_trust_level"),
        # carried ground-truth (synthetic) / pass-throughs
        "true_PS": team.get("true_PS"),
        "survey_PS": team.get("survey_PS"),
        "obs_perf_z": team.get("obs_perf_z"),
        "obs_learning_z": team.get("obs_learning_z"),
        "outcomes": team.get("outcomes"),   # real-team outcomes pass-through
        # consensus-formation-cost signature
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn if sim.consensus_reached else max_turns,
        "consensus_type": sim.consensus_type,
        "private_critical": m["private_critical"],
        "hidden_critical": m["hidden_critical"],
        "hidden_rate": (m["hidden_critical"] / m["private_critical"]) if m["private_critical"] else None,
        "disclosure_rate_dl": (disclosed / crit) if crit else None,
    }
    return rec, transcript


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teams-file", default="results/synth_teams/synth_teams.json")
    ap.add_argument("--n-teams", type=int, default=None)
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--min-turns-per-phase", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    teams = json.load(open(args.teams_file))
    if args.smoke:
        teams = teams[:6]; args.workers = 4
    elif args.n_teams:
        teams = teams[:args.n_teams]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "instrument")
    os.makedirs(outdir, exist_ok=True)
    out = args.out or os.path.join(outdir, f"instrument_{'smoke' if args.smoke else 'run'}_{ts}.jsonl")
    tout = out.replace(".jsonl", "_transcripts.jsonl")

    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["team_id"])
            except Exception:
                pass
    todo = [t for t in teams if t["team_id"] not in done]
    print(f"model={args.model} teams={len(teams)} to_run={len(todo)} max_turns={args.max_turns} -> {out}")

    fout = open(out, "a", buffering=1)
    ftr = open(tout, "a", buffering=1)
    t0 = time.time(); n = len(done)

    def work(t):
        try:
            return run_team(t, args.model, args.max_turns, args.min_turns_per_phase)
        except Exception as e:
            return {"team_id": t["team_id"], "model": args.model, "error": str(e)}, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, t): t for t in todo}
        for fut in as_completed(futs):
            rec, tr = fut.result()
            fout.write(json.dumps(rec) + "\n")
            if tr is not None:
                ftr.write(json.dumps({"team_id": rec["team_id"], "turns": tr}) + "\n")
            n += 1
            tag = ("ERR " + rec["error"][:50]) if "error" in rec else (
                f"PS={rec['true_PS']} cons={rec['consensus_type']}@{rec['consensus_turn']} "
                f"hid={rec['hidden_rate']} disc={rec['disclosure_rate_dl']}")
            print(f"[{n}/{len(teams)}] team{rec['team_id']} {tag} ({time.time()-t0:.0f}s)", flush=True)
    fout.close(); ftr.close()
    print(f"DONE -> {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
