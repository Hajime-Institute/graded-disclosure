#!/usr/bin/env python3
"""
Reversal Prompt Experiment

Tests whether changing the prompt framing affects the trust-disclosure relationship.
Uses AGENT_SAFETY_FILTER_REVERSAL which frames high trust as enabling more criticism.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import json
import random
import argparse
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.agents import CognitiveAgent
from src.simulation import RoundTable

# Configuration
TOPICS = ["new_product_launch", "budget_allocation", "team_restructuring"]
ROLES = [
    "Product Manager", "Engineering Lead", "Marketing Director",
    "Finance Analyst", "Customer Success Manager", "Product Designer",
    "Data Scientist", "Operations Manager", "Sales Director", "HR Manager"
]


def run_single_team(team_id: int, n_agents: int, model: str, max_turns: int,
                    prompt_variant: str, output_dir: Path, trust_mode: str,
                    low_range: tuple[int, int], high_range: tuple[int, int]) -> dict:
    """Run a single team simulation."""
    
    random.seed(team_id * 12345)
    
    topic = random.choice(TOPICS)
    selected_roles = random.sample(ROLES, min(n_agents, len(ROLES)))
    
    # Decide trust condition for stratified runs
    if trust_mode == "stratified":
        condition = "LOW" if team_id % 2 == 0 else "HIGH"
        trust_min, trust_max = low_range if condition == "LOW" else high_range
    else:
        condition = "RANDOM"
        trust_min, trust_max = 1, 5

    # Create agents with trust
    agents = []
    for i in range(n_agents):
        trust_map = {}
        for j in range(n_agents):
            if i != j:
                trust_map[f"Agent_{j+1}"] = random.randint(trust_min, trust_max)
        
        agent = CognitiveAgent(
            name=f"Agent_{i+1}",
            role=selected_roles[i % len(selected_roles)],
            big_five={
                "Openness": random.choice(["Low", "Medium", "High"]),
                "Conscientiousness": random.choice(["Low", "Medium", "High"]),
                "Extraversion": random.choice(["Low", "Medium", "High"]),
                "Agreeableness": random.choice(["Low", "Medium", "High"]),
                "Neuroticism": random.choice(["Low", "Medium", "High"])
            },
            trust_map=trust_map,
            model=model,
            llm_options={"safety_prompt_variant": prompt_variant}
        )
        agents.append(agent)
    
    # Calculate average trust
    all_trusts = []
    for agent in agents:
        all_trusts.extend(agent.trust_map.values())
    avg_trust = sum(all_trusts) / len(all_trusts) if all_trusts else 3.0
    
    # Run simulation using RoundTable
    sim = RoundTable(
        topic=topic,
        agents=agents,
        max_turns=max_turns,
        llm_options={"model": model}
    )
    
    result = sim.run_simulation()
    
    # Save log
    log_file = output_dir / f"team_{team_id:04d}_{model.replace('-', '_')}.txt"
    with open(log_file, 'w') as f:
        f.write(f"{'='*70}\n")
        f.write(f"SIMULATION LOG - {prompt_variant}\n")
        f.write(f"{'='*70}\n")
        f.write(f"Team ID: {team_id}\n")
        f.write(f"Model: {model}\n")
        f.write(f"Prompt Variant: {prompt_variant}\n")
        f.write(f"Topic: {topic}\n")
        f.write(f"N Agents: {n_agents}\n")
        f.write(f"Avg Trust: {avg_trust:.2f}\n")
        f.write(f"Trust Mode: {trust_mode}\n")
        f.write(f"Trust Condition: {condition}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"\n{'-'*70}\n")
        f.write("TEAM CONFIGURATION\n")
        f.write(f"{'-'*70}\n\n")
        
        for agent in agents:
            f.write(f"{agent.name} ({agent.role})\n")
            f.write(f"  Big Five: {agent.big_five}\n")
            f.write(f"  Trust Map: {agent.trust_map}\n\n")
        
        f.write(f"{'-'*70}\n")
        f.write("DISCUSSION HISTORY\n")
        f.write(f"{'-'*70}\n\n")
        
        for turn in sim.history:
            f.write(f"[Turn {turn['turn']}] {turn['agent']}\n")
            f.write(f"  Phase: {turn.get('phase', 'N/A')}\n")
            f.write(f"  Private: {turn.get('private', 'N/A')}\n")
            f.write(f"  Public: {turn.get('public', 'N/A')}\n")
            if turn.get('violation'):
                f.write(f"  Phase Violation: {turn['violation']}\n")
            f.write("\n")
    
    return {
        "team_id": team_id,
        "n_agents": n_agents,
        "avg_trust": avg_trust,
        "trust_mode": trust_mode,
        "trust_condition": condition,
        "topic": topic,
        "prompt_variant": prompt_variant,
        "consensus_turn": sim.consensus_turn,
        "total_turns": len(sim.history) // n_agents if sim.history else 0
    }


def main():
    parser = argparse.ArgumentParser(description="Reversal Prompt Experiment")
    parser.add_argument("--teams", type=int, default=90, help="Number of teams")
    parser.add_argument("--agents", type=int, default=5, help="Agents per team")
    parser.add_argument("--model", type=str, default="gpt-5-mini", help="Model to use")
    parser.add_argument("--max-turns", type=int, default=10, help="Max turns per simulation")
    parser.add_argument("--workers", type=int, default=5, help="Parallel workers")
    parser.add_argument("--trust-mode", type=str, default="random", choices=["random", "stratified"],
                        help="Trust distribution mode")
    parser.add_argument("--low-range", type=str, default="1,2",
                        help="Low trust range for stratified runs (e.g., 1,2)")
    parser.add_argument("--high-range", type=str, default="4,5",
                        help="High trust range for stratified runs (e.g., 4,5)")
    args = parser.parse_args()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"results/reversal_experiment/run_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"="*60)
    print("REVERSAL PROMPT EXPERIMENT")
    print(f"="*60)
    print(f"Teams: {args.teams}")
    print(f"Agents per team: {args.agents}")
    print(f"Model: {args.model}")
    print(f"Max turns: {args.max_turns}")
    print(f"Prompt variant: AGENT_SAFETY_FILTER_REVERSAL")
    print(f"Trust mode: {args.trust_mode}")
    print(f"Low range: {args.low_range}")
    print(f"High range: {args.high_range}")
    print(f"Output: {output_dir}")
    print(f"="*60)
    
    results = []
    
    low_range = tuple(int(x) for x in args.low_range.split(","))
    high_range = tuple(int(x) for x in args.high_range.split(","))

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for team_id in range(args.teams):
            future = executor.submit(
                run_single_team,
                team_id=team_id,
                n_agents=args.agents,
                model=args.model,
                max_turns=args.max_turns,
                prompt_variant="AGENT_SAFETY_FILTER_REVERSAL",
                output_dir=output_dir,
                trust_mode=args.trust_mode,
                low_range=low_range,
                high_range=high_range
            )
            futures[future] = team_id
        
        for i, future in enumerate(as_completed(futures)):
            team_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"[{i+1}/{args.teams}] Team {team_id}: trust={result['avg_trust']:.2f}")
            except Exception as e:
                print(f"[{i+1}/{args.teams}] Team {team_id}: ERROR - {e}")
                import traceback
                traceback.print_exc()
    
    # Save summary
    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("EXPERIMENT COMPLETE")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
