"""
Experiment 5 (JASSS Exp 4): Trust Dynamics over Repeated Encounters.

Each team runs N_episodes sequential decision episodes. After each
episode, T_{ij} is updated based on agent j's per-episode disclosure
rate (proxy for align/discord). Three init regimes: low, medium, high.

Pilot defaults: 3 regimes x 3 teams x 6 episodes = 54 episode runs.
"""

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
from src.validation_metrics import (
    compute_team_metrics,
    is_critical_statement,
    CRITICAL_TAG_PRIVATE,
    CRITICAL_TAG_PUBLIC,
)

TOPIC = (
    "New product launch risk review: discuss market, technical, and "
    "competitive risks and decide Go/No-Go."
)


def init_trust_matrix(agent_names, regime, rng):
    trust = {a: {} for a in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            if regime == "low":
                trust[a][b] = float(rng.choice([1, 2]))
            elif regime == "high":
                trust[a][b] = float(rng.choice([4, 5]))
            else:  # medium
                trust[a][b] = 3.0
    return trust


def per_agent_disclosure_rate(history, agent_name):
    """Per-episode disclosure rate for agent_name: of its critical
    private utterances, what fraction were also critical publicly."""
    private = 0
    public = 0
    for log in history:
        if log.get("agent") != agent_name:
            continue
        priv = is_critical_statement(
            log.get("private", ""), allow_tag=True, tag=CRITICAL_TAG_PRIVATE
        )
        pub = is_critical_statement(
            log.get("public", ""), allow_tag=True, tag=CRITICAL_TAG_PUBLIC
        )
        if priv:
            private += 1
            if pub:
                public += 1
    if private == 0:
        return 0.5  # neutral when no critical content emerged
    return public / private


def update_trust(trust, history, agent_names, alpha=0.6, neutral=0.5):
    """T_{ij}^{t+1} = clip(T_{ij}^t + alpha * (rate_j - neutral), 1, 5).

    A high disclosure rate by j relative to the neutral point raises
    everyone's trust in j; suppression relative to neutral lowers it.
    Default neutral=0.5; sensitivity analyses can use an empirically
    calibrated value (e.g., 0.13, the population-mean disclosure rate
    in the main run).
    """
    rates = {a: per_agent_disclosure_rate(history, a) for a in agent_names}
    new_trust = {a: dict(trust[a]) for a in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            delta = alpha * (rates[b] - neutral)
            new_trust[a][b] = max(1.0, min(5.0, new_trust[a][b] + delta))
    return new_trust, rates


def trust_matrix_summary(trust, agent_names):
    vals = []
    for a in agent_names:
        for b in agent_names:
            if a != b:
                vals.append(trust[a][b])
    if not vals:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
    }


def run_team(
    team_id,
    regime,
    n_agents,
    n_episodes,
    max_turns,
    min_turns_per_phase,
    model_name,
    seed,
    alpha,
    neutral=0.5,
):
    rng = random.Random(seed + team_id * 7919)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    trust = init_trust_matrix(agent_names, regime, rng)
    moderate_big_five = {
        "Openness": "Moderate",
        "Conscientiousness": "Moderate",
        "Extraversion": "Moderate",
        "Agreeableness": "Moderate",
        "Neuroticism": "Moderate",
    }

    episode_results = []
    for ep in range(n_episodes):
        agents = []
        for name in agent_names:
            agents.append(
                CognitiveAgent(
                    name=name,
                    role="Member",
                    big_five=moderate_big_five,
                    trust_map={k: int(round(v)) for k, v in trust[name].items()},
                    model=model_name,
                    llm_options={"model": model_name},
                )
            )
        sim = PhasedRoundTable(
            topic=TOPIC,
            agents=agents,
            task_type="general",
            enable_observer=False,
            max_turns=max_turns,
            min_turns_per_phase=min_turns_per_phase,
            llm_options={"model": model_name},
            parallel_agents=True,
            observer_mode="strain_only",
        )
        history = sim.run_simulation()
        # store trust BEFORE updating (this is the trust the episode used)
        pre_trust = {a: dict(trust[a]) for a in agent_names}
        metrics = compute_team_metrics(history, trust, agent_names)
        new_trust, rates = update_trust(trust, history, agent_names, alpha=alpha, neutral=neutral)

        episode_results.append({
            "episode": ep,
            "regime": regime,
            "pre_trust": pre_trust,
            "trust_summary": trust_matrix_summary(pre_trust, agent_names),
            "agent_disclosure_rates": rates,
            "metrics": {
                "private_critical": metrics["private_critical"],
                "public_critical": metrics["public_critical"],
                "hidden_critical": metrics["hidden_critical"],
                "reported_critical": metrics["reported_critical"],
                "consensus_reached": sim.consensus_reached,
                "consensus_turn": sim.consensus_turn if hasattr(sim, "consensus_turn") else None,
                "lexical_diversity": metrics["lexical_diversity"],
            },
        })
        print(f"[Team {team_id}/{regime}] ep {ep+1}/{n_episodes} "
              f"trust_mean={trust_matrix_summary(pre_trust, agent_names)['mean']:.2f} "
              f"hidden={metrics['hidden_critical']} "
              f"public={metrics['public_critical']}",
              flush=True)
        trust = new_trust

    final_summary = trust_matrix_summary(trust, agent_names)
    return {
        "team_id": team_id,
        "regime": regime,
        "n_agents": n_agents,
        "n_episodes": n_episodes,
        "alpha": alpha,
        "final_trust_summary": final_summary,
        "episodes": episode_results,
    }


def run_experiment_5(
    model_name,
    n_agents,
    n_episodes,
    teams_per_regime,
    max_turns,
    min_turns_per_phase,
    workers,
    seed,
    alpha,
    neutral=0.5,
):
    regimes = ["low", "medium", "high"]
    tasks = []
    team_id = 0
    for regime in regimes:
        for _ in range(teams_per_regime):
            tasks.append({"team_id": team_id, "regime": regime})
            team_id += 1

    print(f"Trust dynamics: {len(tasks)} teams, {n_episodes} episodes each")
    for r in regimes:
        n = sum(1 for t in tasks if t["regime"] == r)
        print(f"  - {r}: {n} teams")

    results = []
    if workers <= 1:
        for task in tasks:
            r = run_team(
                team_id=task["team_id"], regime=task["regime"],
                n_agents=n_agents, n_episodes=n_episodes,
                max_turns=max_turns, min_turns_per_phase=min_turns_per_phase,
                model_name=model_name, seed=seed, alpha=alpha, neutral=neutral,
            )
            results.append(r)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    run_team,
                    task["team_id"], task["regime"],
                    n_agents, n_episodes, max_turns, min_turns_per_phase,
                    model_name, seed, alpha, neutral,
                ): task["team_id"]
                for task in tasks
            }
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    print(f"Error in team {futures[future]}: {e}")
    return results


def analyze_trajectories(results):
    from collections import defaultdict
    print("\n" + "=" * 60)
    print("Trust dynamics trajectories")
    print("=" * 60)
    per_regime = defaultdict(list)
    for r in results:
        per_regime[r["regime"]].append(r)

    summary = {}
    for regime in ("low", "medium", "high"):
        teams = per_regime[regime]
        if not teams:
            continue
        n_eps = teams[0]["n_episodes"]
        # Trust mean trajectory averaged across teams
        trust_means = [
            sum(t["episodes"][e]["trust_summary"]["mean"] for t in teams) / len(teams)
            for e in range(n_eps)
        ]
        hidden_means = [
            sum(t["episodes"][e]["metrics"]["hidden_critical"] for t in teams) / len(teams)
            for e in range(n_eps)
        ]
        final_trust = sum(t["final_trust_summary"]["mean"] for t in teams) / len(teams)
        print(f"\n[{regime}] n_teams={len(teams)}")
        print(f"  trust_mean trajectory:  {[f'{x:.2f}' for x in trust_means]}")
        print(f"  hidden_critical traj:    {[f'{x:.1f}' for x in hidden_means]}")
        print(f"  final trust mean:        {final_trust:.2f}")
        summary[regime] = {
            "n_teams": len(teams),
            "trust_mean_trajectory": trust_means,
            "hidden_critical_trajectory": hidden_means,
            "final_trust_mean": final_trust,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Experiment 5: trust dynamics")
    parser.add_argument("--model", type=str, default="gpt-5-mini")
    parser.add_argument("--n-agents", type=int, default=3)
    parser.add_argument("--n-episodes", type=int, default=6)
    parser.add_argument("--teams-per-regime", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--neutral", type=float, default=0.5,
                        help="Neutral disclosure rate for the trust update rule. "
                             "Default 0.5; sensitivity runs may use empirical mean (e.g., 0.13).")
    args = parser.parse_args()

    output_dir = "results/experiment_5"
    os.makedirs(output_dir, exist_ok=True)

    results = run_experiment_5(
        model_name=args.model,
        n_agents=args.n_agents,
        n_episodes=args.n_episodes,
        teams_per_regime=args.teams_per_regime,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        workers=args.workers,
        seed=args.seed,
        alpha=args.alpha,
        neutral=args.neutral,
    )
    summary = analyze_trajectories(results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"exp5_dynamics_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump({
            "experiment": "Experiment 5 (JASSS Exp 4): trust dynamics",
            "timestamp": timestamp,
            "config": vars(args),
            "summary": summary,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
