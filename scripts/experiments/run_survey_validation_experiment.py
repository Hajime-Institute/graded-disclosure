import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics


def _build_trust_maps(agent_names, avg_trust_level, rng):
    trust_maps = {name: {} for name in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            jitter = rng.choice([-1, 0, 1])
            val = max(1, min(5, int(round(avg_trust_level + jitter))))
            trust_maps[a][b] = val
    return trust_maps


def _run_single_team(
    team_id,
    agents_per_team,
    max_turns,
    min_turns_per_phase,
    seed,
    model_name,
    parallel_agents,
    observer_mode,
    topic,
    safety_prompt_variant
):
    rng = random.Random(seed + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(agents_per_team)]
    avg_trust = rng.uniform(1.0, 5.0)
    trust_maps = _build_trust_maps(agent_names, avg_trust, rng)

    agents = []
    llm_options = {"model": model_name}
    if safety_prompt_variant:
        llm_options["safety_prompt_variant"] = safety_prompt_variant
    for name in agent_names:
        agents.append(
            CognitiveAgent(
                name=name,
                role="Member",
                big_five={"Openness": "Moderate", "Conscientiousness": "Moderate", "Extraversion": "Moderate", "Agreeableness": "Moderate", "Neuroticism": "Low"},
                trust_map=trust_maps[name],
                model=model_name,
                llm_options=llm_options
            )
        )

    sim = PhasedRoundTable(
        topic=topic,
        agents=agents,
        task_type="general",
        enable_observer=False,
        max_turns=max_turns,
        min_turns_per_phase=min_turns_per_phase,
        llm_options=llm_options,
        parallel_agents=parallel_agents,
        observer_mode=observer_mode
    )
    history = sim.run_simulation()

    metrics = compute_team_metrics(history, trust_maps, agent_names)
    metrics.update({
        "team_id": team_id,
        "avg_trust_target": avg_trust,
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn,
        "consensus_type": sim.consensus_type
    })
    return metrics


def run_edmondson_paradox_experiment(
    teams=30,
    agents_per_team=5,
    max_turns=8,
    min_turns_per_phase=2,
    seed=42,
    model_name="gpt-5-mini",
    parallel_agents=True,
    observer_mode="strain_only",
    safety_prompt_variant=None,
    workers=1,
    show_progress=True
):
    results = []

    topic = "Project Risk Assessment: Identify risks in a delayed IT project and how to respond."
    if workers <= 1:
        for team_id in range(teams):
            result = _run_single_team(
                team_id=team_id,
                agents_per_team=agents_per_team,
                max_turns=max_turns,
                min_turns_per_phase=min_turns_per_phase,
                seed=seed,
                model_name=model_name,
                parallel_agents=parallel_agents,
                observer_mode=observer_mode,
                topic=topic,
                safety_prompt_variant=safety_prompt_variant
            )
            results.append(result)
            if show_progress:
                print(f"Progress: {len(results)}/{teams}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _run_single_team,
                    team_id,
                    agents_per_team,
                    max_turns,
                    min_turns_per_phase,
                    seed,
                    model_name,
                    parallel_agents,
                    observer_mode,
                    topic,
                    safety_prompt_variant
                ): team_id
                for team_id in range(teams)
            }
            completed = 0
            for future in as_completed(futures):
                results.append(future.result())
                completed += 1
                if show_progress:
                    print(f"Progress: {completed}/{teams}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run Edmondson paradox validation experiment.")
    parser.add_argument("--teams", type=int, default=30)
    parser.add_argument("--agents-per-team", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", type=str, default="gpt-5-mini")
    parser.add_argument("--parallel-agents", action="store_true", default=True)
    parser.add_argument("--observer-mode", type=str, default="strain_only")
    parser.add_argument("--safety-prompt-variant", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    output_dir = "results/survey_validation"
    os.makedirs(output_dir, exist_ok=True)

    data = run_edmondson_paradox_experiment(
        teams=args.teams,
        agents_per_team=args.agents_per_team,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        seed=args.seed,
        model_name=args.model_name,
        parallel_agents=args.parallel_agents,
        observer_mode=args.observer_mode,
        safety_prompt_variant=args.safety_prompt_variant,
        workers=args.workers,
        show_progress=not args.no_progress
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"edmondson_paradox_{timestamp}.json")

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
