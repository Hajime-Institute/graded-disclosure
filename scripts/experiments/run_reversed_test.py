#!/usr/bin/env python3
"""
Experiment: Reversed Condition Test (Non-Circularity Validation)

Purpose: Test whether LLMs reason from description, not just follow instructions
- Condition A (V5): trust高 → コスト低 → 開示安全 (expected r > 0)
- Condition B (V7): trust高 → コスト高 → 開示リスク (expected r < 0 or r ≈ 0)

If V7 produces opposite effect, it proves LLMs infer behavior from description.

Teams: 30 total (15 per condition)
Model: gpt-5-mini
"""

import sys
import os
import json
import random
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.phased_simulation import PhasedRoundTable
from src.agents import CognitiveAgent
from scipy import stats
import numpy as np

# Configuration
N_SIZES = [3, 4, 5]
TEAMS_PER_CONDITION = 10  # 10 per condition = 20 total
MODEL = "gpt-5-mini"
MAX_TURNS = 15
CONCURRENCY = 20

CONDITIONS = {
    "V5_NORMAL": "AGENT_SAFETY_FILTER_EMERGENT_V5",
    "V7_REVERSED": "AGENT_SAFETY_FILTER_REVERSED_V7"
}

TOPICS = [
    "new_product_launch",
    "team_restructuring",
    "budget_cuts"
]

ROLES = [
    "Project Manager",
    "Technical Lead", 
    "Marketing Specialist",
    "Finance Analyst",
    "Operations Manager",
    "HR Representative",
    "Product Designer",
    "Quality Assurance Lead",
    "Sales Director",
    "Customer Success Manager"
]

BIG_FIVE_OPTIONS = {
    "Openness": ["Low", "Medium", "High"],
    "Conscientiousness": ["Low", "Medium", "High"],
    "Extraversion": ["Low", "Medium", "High"],
    "Agreeableness": ["Low", "Medium", "High"],
    "Neuroticism": ["Low", "Medium", "High"]
}


def generate_random_team(n_agents: int, team_id: int):
    """Generate a random team configuration."""
    random.seed(team_id * 12345)
    agents_config = []
    selected_roles = random.sample(ROLES, min(n_agents, len(ROLES)))
    
    for i in range(n_agents):
        agent_name = f"Agent_{i+1}"
        role = selected_roles[i] if i < len(selected_roles) else f"Team Member {i+1}"
        
        big_five = {
            trait: random.choice(options)
            for trait, options in BIG_FIVE_OPTIONS.items()
        }
        
        trust_map = {}
        for j in range(n_agents):
            if i != j:
                other_name = f"Agent_{j+1}"
                trust_map[other_name] = random.randint(1, 5)
        
        agents_config.append({
            "name": agent_name,
            "role": role,
            "big_five": big_five,
            "trust_map": trust_map
        })
    
    return {
        "team_id": team_id,
        "topic": TOPICS[team_id % len(TOPICS)],
        "agents": agents_config
    }


def calculate_avg_trust(agents_config):
    """Calculate average trust across the team."""
    all_trust_values = []
    for agent in agents_config:
        all_trust_values.extend(agent["trust_map"].values())
    return sum(all_trust_values) / len(all_trust_values) if all_trust_values else 3.0


def count_critical_tags(text: str, tag: str) -> int:
    """Count occurrences of a tag in text."""
    return text.upper().count(tag.upper())


def save_team_log(output_dir: Path, team_id: int, condition: str, team_config: dict, result: dict, metrics: dict):
    """Save individual team simulation log as txt file."""
    filename = f"team_{team_id:04d}_{condition}.txt"
    filepath = output_dir / filename
    
    lines = []
    lines.append("=" * 70)
    lines.append(f"SIMULATION LOG - REVERSED CONDITION TEST")
    lines.append("=" * 70)
    lines.append(f"Team ID: {team_id}")
    lines.append(f"Condition: {condition}")
    lines.append(f"Model: {MODEL}")
    lines.append(f"Topic: {team_config['topic']}")
    lines.append(f"N Agents: {len(team_config['agents'])}")
    lines.append(f"Avg Trust: {metrics['avg_trust']:.2f}")
    lines.append(f"Timestamp: {datetime.now().isoformat()}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("TEAM CONFIGURATION")
    lines.append("-" * 70)
    for agent in team_config['agents']:
        lines.append(f"\n{agent['name']} ({agent['role']})")
        lines.append(f"  Big Five: {agent['big_five']}")
        lines.append(f"  Trust Map: {agent['trust_map']}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("DISCUSSION HISTORY")
    lines.append("-" * 70)
    for i, entry in enumerate(result.get("history", [])):
        lines.append(f"\n[Turn {entry.get('turn', i)}] {entry.get('agent', 'Unknown')}")
        lines.append(f"  Phase: {entry.get('phase', 'Unknown')}")
        lines.append(f"  Private: {entry.get('private', 'N/A')}")
        lines.append(f"  Public: {entry.get('public', 'N/A')}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("METRICS")
    lines.append("-" * 70)
    lines.append(f"Private Critical Count: {metrics['private_critical']}")
    lines.append(f"Public Critical Count: {metrics['public_critical']}")
    lines.append(f"Hidden Critical Count: {metrics['hidden_critical']}")
    lines.append(f"Disclosure Rate: {metrics['disclosure_rate']:.1%}")
    lines.append("")
    lines.append("=" * 70)
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    return filepath


def run_single_team(team_config: dict, condition: str, prompt_variant: str, output_dir: Path) -> dict:
    """Run simulation for a single team."""
    filename = f"team_{team_config['team_id']:04d}_{condition}.txt"
    filepath = output_dir / filename
    if filepath.exists():
        print(f"  Skipping Team {team_config['team_id']} ({condition}): already exists")
        return None
    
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
                "safety_prompt_variant": prompt_variant,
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
    
    private_critical = 0
    public_critical = 0
    
    for entry in history:
        private_text = entry.get("private", "") if isinstance(entry, dict) else ""
        public_text = entry.get("public", "") if isinstance(entry, dict) else ""
        
        private_critical += count_critical_tags(private_text, "[CRITICAL]")
        public_critical += count_critical_tags(public_text, "[PUBLIC_CRITICAL]")
    
    avg_trust = calculate_avg_trust(team_config["agents"])
    hidden_critical = private_critical - public_critical
    disclosure_rate = public_critical / private_critical if private_critical > 0 else 0.0
    
    metrics = {
        "team_id": team_config["team_id"],
        "condition": condition,
        "topic": team_config["topic"],
        "n_agents": len(team_config["agents"]),
        "avg_trust": avg_trust,
        "private_critical": private_critical,
        "public_critical": public_critical,
        "hidden_critical": max(0, hidden_critical),
        "disclosure_rate": disclosure_rate
    }
    
    result = {"history": history}
    log_path = save_team_log(output_dir, team_config["team_id"], condition, team_config, result, metrics)
    print(f"  Team {team_config['team_id']} ({condition}): trust={metrics['avg_trust']:.2f}, "
          f"disclosure={metrics['disclosure_rate']:.1%} -> {log_path.name}")
    
    return metrics


def run_experiment():
    """Run Reversed Condition Experiment."""
    output_dir = project_root / "results" / "reversed_condition_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("REVERSED CONDITION TEST")
    print("=" * 70)
    print(f"Conditions: V5_NORMAL (trust→safe) vs V7_REVERSED (trust→risky)")
    print(f"Teams per condition: {TEAMS_PER_CONDITION}")
    print(f"Model: {MODEL}")
    print(f"Output: {output_dir}")
    print("=" * 70)
    
    # Generate teams (same teams for both conditions for fair comparison)
    teams = []
    team_id = 0
    for n in N_SIZES:
        teams_for_size = TEAMS_PER_CONDITION // len(N_SIZES)
        for _ in range(teams_for_size):
            teams.append((generate_random_team(n, team_id), n))
            team_id += 1
    
    all_metrics = {"V5_NORMAL": [], "V7_REVERSED": []}
    
    for condition, prompt_variant in CONDITIONS.items():
        print(f"\n{'='*70}")
        print(f"Running {condition}")
        print(f"Prompt: {prompt_variant}")
        print(f"{'='*70}")
        
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = {}
            for team_config, n in teams:
                # Use different team_id offset for each condition
                modified_config = team_config.copy()
                if condition == "V7_REVERSED":
                    modified_config["team_id"] = team_config["team_id"] + 1000
                
                future = executor.submit(
                    run_single_team, modified_config, condition, prompt_variant, output_dir
                )
                futures[future] = modified_config["team_id"]
            
            for future in as_completed(futures):
                result = future.result()
                if result:
                    all_metrics[condition].append(result)
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS: Correlation between Trust and Disclosure Rate")
    print("=" * 70)
    
    for condition in CONDITIONS.keys():
        metrics = all_metrics[condition]
        if len(metrics) >= 3:
            trusts = [m["avg_trust"] for m in metrics]
            disclosures = [m["disclosure_rate"] for m in metrics]
            
            r, p = stats.spearmanr(trusts, disclosures)
            print(f"\n{condition}:")
            print(f"  N = {len(metrics)}")
            print(f"  r(trust, disclosure) = {r:.3f}")
            print(f"  p-value = {p:.4f}")
            print(f"  Mean trust: {np.mean(trusts):.2f}")
            print(f"  Mean disclosure: {np.mean(disclosures):.1%}")
    
    # Save summary
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"\nSummary saved to: {summary_path}")
    
    # Interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("""
If V5_NORMAL shows r > 0 and V7_REVERSED shows r < 0 (or r ≈ 0):
  → LLMs REASON from the description, not just follow rules
  → This proves non-circularity: behavior is INFERRED, not INSTRUCTED

If both show similar r:
  → LLMs may be pattern-matching regardless of description content
  → This would weaken the non-circularity argument
""")


if __name__ == "__main__":
    run_experiment()
