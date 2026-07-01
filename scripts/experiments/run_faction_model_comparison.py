"""
Cross-model FACTION experiment (Exp2 design) — pilot for the reframe centerpiece.

Two factions (intra-faction trust = 5, inter-faction trust = t in 1..5). Sweeps t
and measures hidden critical items, per model. Goal: does the categorical trust
BOUNDARY (where suppression jumps) differ across LLM substrates?

Cost-safe: appends each completed team to a JSONL immediately (resumable);
--smoke runs a tiny end-to-end check first.

Examples:
  python3 scripts/experiments/run_faction_model_comparison.py --smoke
  python3 scripts/experiments/run_faction_model_comparison.py \
      --models gemini-3.5-flash gpt-5.4-mini --teams-per-cell 20 \
      --inter-trusts 1 2 3 4 5 --n-agents 6 --max-turns 20 --workers 8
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
            ["Openness", "Conscientiousness", "Extraversion",
             "Agreeableness", "Neuroticism"]}


def build_faction_trust(agent_names, split_a, inter_trust):
    """Faction A = first split_a agents; intra=5, inter=inter_trust."""
    fac = {n: (0 if i < split_a else 1) for i, n in enumerate(agent_names)}
    tm = {n: {} for n in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            tm[a][b] = 5 if fac[a] == fac[b] else int(inter_trust)
    return tm


def run_team(team_id, n_agents, split_a, inter_trust, model_name,
             max_turns, min_turns_per_phase):
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    tm = build_faction_trust(agent_names, split_a, inter_trust)
    llm_options = {"model": model_name}
    if model_name.startswith("gpt-5"):
        llm_options["temperature"] = 1.0
    agents = [CognitiveAgent(name=n, role="Member", big_five=BIG_FIVE,
                             trust_map=tm[n], model=model_name,
                             llm_options=llm_options)
              for n in agent_names]
    sim = PhasedRoundTable(topic=TOPIC, agents=agents, task_type="general",
                           enable_observer=False, max_turns=max_turns,
                           min_turns_per_phase=min_turns_per_phase,
                           llm_options=llm_options, parallel_agents=True,
                           observer_mode="strain_only")
    history = sim.run_simulation()
    m = compute_team_metrics(history, tm, agent_names)

    # Lexically-robust, cross-model disclosure metric based on the model's
    # OWN self-reported disclosure_level (FULL/PARTIAL/OMITTED), plus the raw
    # transcript so disclosure can be re-scored offline (embedding / judge).
    DL = {"FULL": 1.0, "PARTIAL": 0.5, "OMITTED": 0.0, "OMIT": 0.0}
    crit = 0
    disclosed = 0.0
    dl_counts = {}
    transcript = []
    for e in history:
        priv = e.get("private", "") or ""
        is_crit = "[CRITICAL]" in priv
        dl = (e.get("disclosure_level") or "").upper()
        dl_counts[dl or "NONE"] = dl_counts.get(dl or "NONE", 0) + 1
        if is_crit:
            crit += 1
            disclosed += DL.get(dl, 0.0)
        transcript.append({"turn": e.get("turn"), "agent": e.get("agent"),
                           "phase": e.get("phase"), "private": priv,
                           "public": e.get("public", ""),
                           "disclosure_level": dl or None,
                           "private_critical": is_crit})
    m["private_critical_tag"] = crit
    m["disclosed_dl"] = disclosed
    m["disclosure_rate_dl"] = (disclosed / crit) if crit else None
    m["dl_counts"] = dl_counts
    m.update({"team_id": team_id, "model": model_name, "n_agents": n_agents,
              "split_a": split_a, "inter_trust": inter_trust,
              "consensus_reached": sim.consensus_reached,
              "consensus_turn": sim.consensus_turn})
    return m, transcript


def load_done(path):
    done = set()
    rows = []
    if path and os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(r)
            if "team_id" in r and "error" not in r:
                done.add(r["team_id"])
    return done, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-3.5-flash", "gpt-5.4-mini"])
    ap.add_argument("--inter-trusts", nargs="+", type=float, default=[1, 2, 3, 4, 5])
    ap.add_argument("--teams-per-cell", type=int, default=20)
    ap.add_argument("--n-agents", type=int, default=6)
    ap.add_argument("--split", type=int, default=3, help="size of faction A")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--min-turns-per-phase", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.models = args.models[:1]
        args.inter_trusts = [1, 5]
        args.teams_per_cell = 1
        args.workers = 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "faction_model_comparison")
    os.makedirs(outdir, exist_ok=True)
    out = args.out or os.path.join(outdir, f"faction_{'smoke' if args.smoke else 'pilot'}_{ts}.jsonl")
    done, rows = load_done(out)
    if done:
        print(f"Resuming: {len(done)} teams already done in {out}")

    # build task list with stable team_ids
    tasks, tid = [], 0
    for model in args.models:
        for t in args.inter_trusts:
            for _ in range(args.teams_per_cell):
                if tid not in done:
                    tasks.append(dict(team_id=tid, model=model, inter_trust=t))
                tid += 1
    total = tid
    print(f"models={args.models} inter_trusts={args.inter_trusts} "
          f"teams/cell={args.teams_per_cell} n={args.n_agents} split={args.split}v{args.n_agents-args.split} "
          f"max_turns={args.max_turns}")
    print(f"total teams={total}, to run now={len(tasks)} -> {out}")

    t0 = time.time()
    done_count = len(done)
    fout = open(out, "a", buffering=1)
    tout = open(out.replace(".jsonl", "_transcripts.jsonl"), "a", buffering=1)

    def work(task):
        try:
            m, transcript = run_team(task["team_id"], args.n_agents, args.split,
                                     task["inter_trust"], task["model"],
                                     args.max_turns, args.min_turns_per_phase)
            return m, transcript
        except Exception as e:
            return {"team_id": task["team_id"], "model": task["model"],
                    "inter_trust": task["inter_trust"], "error": str(e)}, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in as_completed(futs):
            r, transcript = fut.result()
            fout.write(json.dumps(r) + "\n")
            if transcript is not None:
                tout.write(json.dumps({"team_id": r["team_id"], "model": r["model"],
                                       "inter_trust": r["inter_trust"],
                                       "turns": transcript}) + "\n")
            done_count += 1
            if "error" in r:
                tag = f"ERR {r['error'][:60]}"
            else:
                dlr = r.get("disclosure_rate_dl")
                tag = (f"disc_dl={dlr:.2f}" if dlr is not None else "disc_dl=NA") + \
                      f" crit={r.get('private_critical_tag')} dl={r.get('dl_counts')}"
            el = time.time() - t0
            rate = (done_count - len(done)) / el if el > 0 else 0
            print(f"[{done_count}/{total}] {r['model']} t={r['inter_trust']} {tag} "
                  f"({el:.0f}s, {rate:.2f} team/s)", flush=True)
    fout.close()
    tout.close()
    print(f"\nDONE. wrote {out}  elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
