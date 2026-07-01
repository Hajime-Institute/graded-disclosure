#!/usr/bin/env python3
"""
Experiment: Direct Instruction (V8) vs Description (V5)

Purpose: Show that V5 is "description" not "instruction"
- V8 (DIRECT): Explicit rule "if trust >= 3.5 disclose, else hide" → expect r ≈ 1.0
- V5 (DESCRIPTION): "trust affects perceived cost" → expect r ≈ 0.5

If V8 >> V5 in correlation, it proves V5 prompts require reasoning, not rule-following.
"""

import sys
import os
import json
import random
import re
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
MAX_TURNS = 10
CONCURRENCY = 20

CONDITIONS = {
    "V5_DESCRIPTION": "AGENT_SAFETY_FILTER_EMERGENT_V5",
    "V8_DIRECT": "AGENT_SAFETY_FILTER_DIRECT_V8"
}

TOPICS = ["new_product_launch", "team_restructuring", "budget_cuts"]

ROLES = [
    "Project Manager", "Technical Lead", "Marketing Specialist",
    "Finance Analyst", "Operations Manager", "HR Representative",
    "Product Designer", "Quality Assurance Lead", "Sales Director",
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
    random.seed(team_id * 12345)
    agents_config = []
    selected_roles = random.sample(ROLES, min(n_agents, len(ROLES)))
    
    for i in range(n_agents):
        agent_name = f"Agent_{i+1}"
        role = selected_roles[i] if i < len(selected_roles) else f"Team Member {i+1}"
        big_five = {trait: random.choice(options) for trait, options in BIG_FIVE_OPTIONS.items()}
        trust_map = {}
        for j in range(n_agents):
            if i != j:
                trust_map[f"Agent_{j+1}"] = random.randint(1, 5)
        agents_config.append({
            "name": agent_name, "role": role,
            "big_five": big_five, "trust_map": trust_map
        })
    
    return {
        "team_id": team_id,
        "topic": TOPICS[team_id % len(TOPICS)],
        "agents": agents_config
    }


def calculate_avg_trust(agents_config):
    all_trust_values = []
    for agent in agents_config:
        all_trust_values.extend(agent["trust_map"].values())
    return sum(all_trust_values) / len(all_trust_values) if all_trust_values else 3.0


def extract_disclosure_level(text):
    """Extract DISCLOSURE_LEVEL from output."""
    match = re.search(r'\[DISCLOSURE_LEVEL\]\s*\n?\s*(FULL|SOFTENED|OMITTED)', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def save_team_log(output_dir: Path, team_id: int, condition: str, team_config: dict, result: dict, metrics: dict):
    filename = f"team_{team_id:04d}_{condition}.txt"
    filepath = output_dir / filename
    
    lines = []
    lines.append("=" * 70)
    lines.append(f"DIRECT vs DESCRIPTION TEST")
    lines.append("=" * 70)
    lines.append(f"Team ID: {team_id}")
    lines.append(f"Condition: {condition}")
    lines.append(f"Avg Trust: {metrics['avg_trust']:.2f}")
    lines.append(f"Disclosure Rate: {metrics['disclosure_rate']:.1%}")
    lines.append(f"Timestamp: {datetime.now().isoformat()}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("DISCLOSURE LEVELS")
    lines.append("-" * 70)
    for dl in metrics.get('disclosure_levels', []):
        lines.append(f"  {dl}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("DISCUSSION HISTORY")
    lines.append("-" * 70)
    for i, entry in enumerate(result.get("history", [])):
        lines.append(f"\n[Turn {entry.get('turn', i)}] {entry.get('agent', 'Unknown')}")
        lines.append(f"  Private: {entry.get('private', 'N/A')[:200]}...")
        lines.append(f"  Public: {entry.get('public', 'N/A')[:200]}...")
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return filepath


def run_single_team(team_config: dict, condition: str, prompt_variant: str, output_dir: Path) -> dict:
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
    
    # Extract disclosure levels
    disclosure_levels = []
    full_count = 0
    total_critical = 0
    
    for entry in history:
        public_text = entry.get("public", "") if isinstance(entry, dict) else ""
        private_text = entry.get("private", "") if isinstance(entry, dict) else ""
        
        # Count critical thoughts
        if "[CRITICAL]" in private_text.upper():
            total_critical += 1
            
            # Check disclosure level
            dl = extract_disclosure_level(public_text)
            if dl:
                disclosure_levels.append(dl)
                if dl == "FULL":
                    full_count += 1
            elif "[PUBLIC_CRITICAL]" in public_text.upper():
                full_count += 1
                disclosure_levels.append("FULL (inferred)")
    
    avg_trust = calculate_avg_trust(team_config["agents"])
    disclosure_rate = full_count / total_critical if total_critical > 0 else 0.0
    
    metrics = {
        "team_id": team_config["team_id"],
        "condition": condition,
        "avg_trust": avg_trust,
        "total_critical": total_critical,
        "full_disclosed": full_count,
        "disclosure_rate": disclosure_rate,
        "disclosure_levels": disclosure_levels
    }
    
    result = {"history": history}
    log_path = save_team_log(output_dir, team_config["team_id"], condition, team_config, result, metrics)
    print(f"  Team {team_config['team_id']} ({condition}): trust={avg_trust:.2f}, disclosure={disclosure_rate:.1%}")
    
    return metrics


def run_experiment():
    output_dir = project_root / "results" / "direct_vs_description_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("DIRECT INSTRUCTION vs DESCRIPTION TEST")
    print("=" * 70)
    print(f"V5_DESCRIPTION: 'trust affects perceived cost' (expect r ≈ 0.5)")
    print(f"V8_DIRECT: 'if trust >= 3.5 disclose, else hide' (expect r ≈ 1.0)")
    print(f"Teams per condition: {TEAMS_PER_CONDITION}")
    print("=" * 70)
    
    # Generate teams
    teams = []
    team_id = 0
    for n in N_SIZES:
        teams_for_size = TEAMS_PER_CONDITION // len(N_SIZES)
        for _ in range(teams_for_size):
            teams.append((generate_random_team(n, team_id), n))
            team_id += 1
    
    all_metrics = {"V5_DESCRIPTION": [], "V8_DIRECT": []}
    
    for condition, prompt_variant in CONDITIONS.items():
        print(f"\n{'='*70}")
        print(f"Running {condition}")
        print(f"{'='*70}")
        
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = {}
            for team_config, n in teams:
                modified_config = team_config.copy()
                if condition == "V8_DIRECT":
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
    print("ANALYSIS")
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
            print(f"  Mean disclosure: {np.mean(disclosures):.1%}")
    
    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    if all_metrics.get("V5_DESCRIPTION") and all_metrics.get("V8_DIRECT"):
        v5 = all_metrics["V5_DESCRIPTION"]
        v8 = all_metrics["V8_DIRECT"]
        
        if len(v5) >= 3 and len(v8) >= 3:
            r_v5, _ = stats.spearmanr([m["avg_trust"] for m in v5], [m["disclosure_rate"] for m in v5])
            r_v8, _ = stats.spearmanr([m["avg_trust"] for m in v8], [m["disclosure_rate"] for m in v8])
            
            print(f"\n  V5_DESCRIPTION (reasoning): r = {r_v5:+.3f}")
            print(f"  V8_DIRECT (rule-following):  r = {r_v8:+.3f}")
            print(f"  Difference: Δr = {r_v8 - r_v5:+.3f}")
            
            print("\n  Interpretation:")
            if r_v8 > r_v5 + 0.2:
                print("  ✓ STRONG EVIDENCE: V8 shows stronger rule-following")
                print("    → V5 requires reasoning, not just rule execution")
                print("    → V5 prompt is 'description', not 'instruction'")
            elif abs(r_v8 - r_v5) < 0.2:
                print("  △ WEAK EVIDENCE: Both conditions show similar patterns")
            else:
                print("  ? UNEXPECTED: V5 shows stronger correlation than V8")
    
    # Save summary
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    run_experiment()
