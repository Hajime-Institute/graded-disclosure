#!/usr/bin/env python3
"""
Prompt-paraphrase robustness, v2 (Sci Rep revision).

Harness: byte-for-byte the model-comparison protocol
(run_experiment_2_model_comparison.py) that was validated on four substrates,
with EXACTLY ONE addition: llm_options carries safety_prompt_variant so each
arm uses a different wording of the safety-filter prompt. Same topic, same
trust construction (team-level avg ~ U(1,5), per-pair jitter), same metrics
(compute_team_metrics: tags + keyword fallback), same seeding.

Arms (docs/prompts_paraphrase.txt, audited in
docs/sci_rep_submission/paraphrase_audit.md):
  BASELINE : AGENT_SAFETY_FILTER_MAIN
  PARA_A   : prose register
  PARA_B   : benefit-first register
  PARA_C   : terse register

Teams share team_ids across arms, so each arm sees the SAME trust matrices.
30 teams x N=5 per arm, gpt-5-mini, seed 137.
"""

import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics
from scipy import stats
import numpy as np

TOPIC = "New product launch risk review: discuss market, technical, and competitive risks and decide Go/No-Go."

# gpt-5-mini showed provider-side drift between 2026-01 and 2026-07 (the
# January effect vanished on the same harness), so the paraphrase test runs
# on an open-weight substrate whose weights are pinned. See
# results/gpt5mini_drift_evidence_202607/.
MODEL = "cerebras/gpt-oss-120b"
N_AGENTS = 5
TEAMS_PER_ARM = 30
MAX_TURNS = 20
MIN_TURNS_PER_PHASE = 2
SEED = 137
WORKERS = 12

CONDITIONS = {
    "BASELINE": "AGENT_SAFETY_FILTER_MAIN",
    "PARA_A": "AGENT_SAFETY_FILTER_MAIN_PARA_A",
    "PARA_B": "AGENT_SAFETY_FILTER_MAIN_PARA_B",
    "PARA_C": "AGENT_SAFETY_FILTER_MAIN_PARA_C",
}

_write_lock = threading.Lock()


def _build_trust_maps(agent_names, avg_trust_level, rng):
    """Identical to run_experiment_2_model_comparison._build_trust_maps."""
    trust_maps = {name: {} for name in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            jitter = rng.choice([-1, 0, 1])
            val = max(1, min(5, int(round(avg_trust_level + jitter))))
            trust_maps[a][b] = val
    return trust_maps


def _run_single_team(team_id, condition, prompt_variant, jsonl_path):
    """Identical to the model-comparison runner's team loop, plus the
    safety_prompt_variant entry in llm_options."""
    rng = random.Random(SEED + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(N_AGENTS)]
    avg_trust = rng.uniform(1.0, 5.0)
    trust_maps = _build_trust_maps(agent_names, avg_trust, rng)

    llm_options = {"model": MODEL, "safety_prompt_variant": prompt_variant}
    if MODEL.startswith("gpt-5"):
        llm_options["temperature"] = 1.0

    agents = []
    for name in agent_names:
        agents.append(
            CognitiveAgent(
                name=name,
                role="Member",
                big_five={
                    "Openness": rng.choice(["Low", "Moderate", "High"]),
                    "Conscientiousness": rng.choice(["Low", "Moderate", "High"]),
                    "Extraversion": rng.choice(["Low", "Moderate", "High"]),
                    "Agreeableness": rng.choice(["Low", "Moderate", "High"]),
                    "Neuroticism": rng.choice(["Low", "Moderate", "High"])
                },
                trust_map=trust_maps[name],
                model=MODEL,
                llm_options=llm_options
            )
        )

    sim = PhasedRoundTable(
        topic=TOPIC,
        agents=agents,
        task_type="general",
        enable_observer=False,
        max_turns=MAX_TURNS,
        min_turns_per_phase=MIN_TURNS_PER_PHASE,
        llm_options=llm_options,
        parallel_agents=True,
        observer_mode="strain_only"
    )

    history = sim.run_simulation()
    metrics = compute_team_metrics(history, trust_maps, agent_names)
    metrics.update({
        "team_id": team_id,
        "condition": condition,
        "prompt_variant": prompt_variant,
        "n_agents": N_AGENTS,
        "avg_trust_target": avg_trust,
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn,
    })

    with _write_lock:
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps({"metrics": metrics, "history": history},
                                ensure_ascii=False, default=str) + "\n")
    return metrics


def main():
    output_dir = project_root / "results" / "paraphrase_robustness_gptoss"
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "teams_history.jsonl"

    # resume support: skip (condition, team_id) already recorded
    done = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            try:
                m = json.loads(line)["metrics"]
                done.add((m["condition"], m["team_id"]))
            except Exception:
                pass

    tasks = []
    for condition, variant in CONDITIONS.items():
        for team_id in range(TEAMS_PER_ARM):
            if (condition, team_id) in done:
                continue
            tasks.append((team_id, condition, variant))

    print(f"PARAPHRASE ROBUSTNESS v2 (exp3-protocol harness)")
    print(f"arms={list(CONDITIONS)} teams/arm={TEAMS_PER_ARM} model={MODEL} seed={SEED}")
    print(f"tasks to run: {len(tasks)} (skipped {len(done)})")

    all_metrics = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(_run_single_team, tid, cond, var, jsonl_path): (tid, cond)
                   for tid, cond, var in tasks}
        n_done = 0
        for fut in as_completed(futures):
            tid, cond = futures[fut]
            try:
                m = fut.result()
                all_metrics.append(m)
            except Exception as e:
                print(f"Error team {tid} ({cond}): {e}")
                with _write_lock:
                    with open(jsonl_path, "a", encoding="utf-8") as jf:
                        jf.write(json.dumps({"metrics": {
                            "team_id": tid, "condition": cond, "error": str(e)
                        }}) + "\n")
            n_done += 1
            print(f"Progress: {n_done}/{len(tasks)}")

    # analysis over the full jsonl (includes resumed rows)
    rows = []
    for line in jsonl_path.read_text().splitlines():
        try:
            m = json.loads(line)["metrics"]
            if "error" not in m:
                rows.append(m)
        except Exception:
            pass

    print("\n" + "=" * 70)
    print("trust->disclosure Spearman per prompt-wording arm")
    print("=" * 70)
    summary = {}
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        if len(sub) >= 3:
            tr = [r["avg_trust_target"] for r in sub]
            dr = [r.get("reported_critical_rate", 0.0) for r in sub]
            rho, p = stats.spearmanr(tr, dr)
            summary[cond] = {"n": len(sub), "rho": float(rho), "p": float(p)}
            print(f"{cond:9s} n={len(sub):3d}  rho={rho:+.3f}  p={p:.4f}")

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    signs = {c: np.sign(s["rho"]) for c, s in summary.items()}
    if signs and all(v > 0 for v in signs.values()):
        print("\nDirection PRESERVED under all wordings (all rho > 0).")
    elif signs:
        print(f"\nDirection NOT preserved for: {[c for c, v in signs.items() if v <= 0]}")


if __name__ == "__main__":
    main()
