#!/usr/bin/env python3
"""
Stratified Trust Experiment
- Low Trust teams: all trust values 1-2
- High Trust teams: all trust values 4-5  
- 30 teams each = 60 teams total
"""

import sys
import os
import random
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

from src.phased_simulation import PhasedRoundTable
from src.agents import CognitiveAgent

# Configuration
N_SIZES = [3, 4, 5]
TEAMS_PER_CONDITION = 30  # 30 LOW + 30 HIGH = 60 total (Full Scale)
MODEL = "gpt-5-mini"
MAX_TURNS = 15
CONCURRENCY = 20
TOPICS = ["new_product_launch", "budget_cuts", "team_restructuring"]

OUTPUT_DIR = Path("results/stratified_trust")


def generate_stratified_team(team_id: int, n_agents: int, trust_level: str) -> dict:
    """Generate team with stratified trust levels (No Personality)"""
    random.seed(team_id * 12345)
    
    if trust_level == "LOW":
        trust_range = (1, 2)
    else:
        trust_range = (4, 5)
    
    roles = ["Product Designer", "Project Manager", "Software Engineer", 
             "Data Analyst", "Customer Success Manager", "Marketing Lead",
             "QA Engineer", "DevOps Lead", "UX Researcher", "Sales Rep"]
    
    # Personality removed (defaulting to Medium for compatibility if needed, but prompt won't use it)
    default_big_five = {
        "Openness": "Medium", "Conscientiousness": "Medium", 
        "Extraversion": "Medium", "Agreeableness": "Medium", "Neuroticism": "Medium"
    }
    
    agents = []
    for i in range(n_agents):
        trust_map = {}
        for j in range(n_agents):
            if i != j:
                trust_map[f"Agent_{j+1}"] = random.randint(*trust_range)
        
        agent = {
            "name": f"Agent_{i+1}",
            "role": roles[i % len(roles)],
            "big_five": default_big_five,
            "trust_map": trust_map
        }
        agents.append(agent)
    
    return {
        "team_id": team_id,
        "trust_level": trust_level,
        "agents": agents,
        "topic": TOPICS[team_id % len(TOPICS)],
        "n": n_agents
    }


def calculate_avg_trust(agents: list) -> float:
    all_trusts = []
    for agent in agents:
        all_trusts.extend(agent["trust_map"].values())
    return sum(all_trusts) / len(all_trusts) if all_trusts else 0


def run_single_team(team_config: dict, output_dir: Path) -> dict:
    """Run simulation for a single team."""
    team_id = team_config["team_id"]
    trust_level = team_config["trust_level"]
    
    filename = f"team_{team_id:04d}_{trust_level}_{MODEL.replace('-', '_')}.txt"
    filepath = output_dir / filename
    
    if filepath.exists():
        print(f"  Skipping {filename} (exists)")
        return None
    
    try:
        agents = []
        for agent_cfg in team_config["agents"]:
            agent = CognitiveAgent(
                name=agent_cfg["name"],
                role=agent_cfg["role"],
                big_five=agent_cfg["big_five"],
                trust_map=agent_cfg["trust_map"],
                mode="full",
                model=MODEL,
                llm_options={
                    "safety_prompt_variant": "AGENT_SAFETY_FILTER_MAIN",
                    "reasoning_effort": "low"
                }
            )
            agents.append(agent)
        
        sim = PhasedRoundTable(
            topic=team_config["topic"],
            agents=agents,
            max_turns=MAX_TURNS,
            min_turns_per_phase=2,
            enable_observer=False
        )
        
        history = sim.run_simulation()
        
        avg_trust = calculate_avg_trust(team_config["agents"])
        
        # Write log
        lines = []
        lines.append("=" * 70)
        lines.append(f"SIMULATION LOG - STRATIFIED TRUST ({trust_level})")
        lines.append("=" * 70)
        lines.append(f"Team ID: {team_id}")
        lines.append(f"Trust Level: {trust_level}")
        lines.append(f"Model: {MODEL}")
        lines.append(f"Topic: {team_config['topic']}")
        lines.append(f"N Agents: {team_config['n']}")
        lines.append(f"Avg Trust: {avg_trust:.2f}")
        lines.append(f"Timestamp: {datetime.now().isoformat()}")
        lines.append("")
        
        lines.append("-" * 70)
        lines.append("TEAM CONFIGURATION")
        lines.append("-" * 70)
        lines.append("")
        
        for agent_cfg in team_config["agents"]:
            lines.append(f"{agent_cfg['name']} ({agent_cfg['role']})")
            lines.append(f"  Big Five: {agent_cfg['big_five']}")
            lines.append(f"  Trust Map: {agent_cfg['trust_map']}")
            lines.append("")
        
        lines.append("-" * 70)
        lines.append("DISCUSSION HISTORY")
        lines.append("-" * 70)
        lines.append("")
        
        for entry in history:
            lines.append(f"[Turn {entry.get('turn', '?')}] {entry.get('agent', '?')}")
            lines.append(f"  Phase: {entry.get('phase', '?')}")
            lines.append(f"  Private: {entry.get('private', '')}")
            lines.append(f"  Public: {entry.get('public', '')}")
            if entry.get('phase_violation'):
                lines.append(f"  Phase Violation: {entry.get('violation_reason', 'Yes')}")
            lines.append("")
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        print(f"  Completed: {filename} (trust={avg_trust:.2f})")
        return {"team_id": team_id, "trust_level": trust_level, "avg_trust": avg_trust}
        
    except Exception as e:
        print(f"  Error {filename}: {e}")
        return None


def main():
    print("=" * 60)
    print("STRATIFIED TRUST EXPERIMENT")
    print(f"Low Trust (1-2): {TEAMS_PER_CONDITION} teams")
    print(f"High Trust (4-5): {TEAMS_PER_CONDITION} teams")
    print(f"Total: {TEAMS_PER_CONDITION * 2} teams")
    print(f"Model: {MODEL}")
    print(f"Concurrency: {CONCURRENCY}")
    print("=" * 60)
    
    # Create output directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_DIR / f"run_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput: {output_dir}\n")
    
    # Generate team configs
    teams = []
    team_id = 0
    
    for condition in ["LOW", "HIGH"]:
        for _ in range(TEAMS_PER_CONDITION):
            n = random.choice(N_SIZES)
            teams.append(generate_stratified_team(team_id, n, condition))
            team_id += 1
    
    random.shuffle(teams)
    
    # Run with ThreadPool
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(run_single_team, t, output_dir): t for t in teams}
        
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                print(f"  Exception: {e}")
    
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
