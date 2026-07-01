#!/usr/bin/env python3
"""
Experiment 1: Main Validation + Edmondson Alignment
V4 Prompt (No theory names, situational risk only, with CoT)

Policy:
- New prompt version data is kept separate from old data
- Each simulation is saved as individual .txt file
- All logs stored in version-specific folder
- Supports resume: skips existing files
"""

import sys
import os
import json
import random
import argparse
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.phased_simulation import PhasedRoundTable
from src.agents import CognitiveAgent
from scipy import stats
import numpy as np

# Configuration for Experiment 1 - FULL SCALE
N_SIZES = [2, 3, 4, 5, 6, 7, 8, 9, 10]  # 9 sizes
TEAMS_PER_N = 30  # 30 teams per N = 270 total
MODELS = ["gpt-5-mini"]
MAX_TURNS = 15  # Balanced for quality and efficiency
CONCURRENCY = 20
PROMPT_VERSION = "MAIN"  # Uses AGENT_SAFETY_FILTER_MAIN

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
    random.seed(team_id * 12345)  # Reproducible randomness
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


def get_output_filename(team_id: int, model: str) -> str:
    """Generate output filename for a team."""
    return f"team_{team_id:04d}_{model.replace('-', '_')}.txt"


def save_team_log(output_dir: Path, team_id: int, model: str, team_config: dict, result: dict, metrics: dict):
    """Save individual team simulation log as txt file."""
    filename = get_output_filename(team_id, model)
    filepath = output_dir / filename
    
    lines = []
    lines.append("=" * 70)
    lines.append(f"SIMULATION LOG - {PROMPT_VERSION}")
    lines.append("=" * 70)
    lines.append(f"Team ID: {team_id}")
    lines.append(f"Model: {model}")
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
        if entry.get('phase_violation'):
            lines.append(f"  Phase Violation: {entry.get('violation_reason', 'Yes')}")
    lines.append("")
    
    lines.append("-" * 70)
    lines.append("METRICS")
    lines.append("-" * 70)
    lines.append(f"Private Critical Count: {metrics['private_critical']}")
    lines.append(f"Public Critical Count: {metrics['public_critical']}")
    lines.append(f"Hidden Critical Count: {metrics['hidden_critical']}")
    lines.append(f"Consensus Reached: {metrics['consensus_reached']}")
    lines.append(f"Consensus Turn: {metrics['consensus_turn']}")
    lines.append(f"Total Turns: {metrics['total_turns']}")
    lines.append("")
    lines.append("=" * 70)
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    return filepath


def run_single_team(team_config: dict, model: str, output_dir: Path) -> dict:
    """Run simulation for a single team."""
    # Check if already exists
    filename = get_output_filename(team_config["team_id"], model)
    filepath = output_dir / filename
    if filepath.exists():
        print(f"  Skipping Team {team_config['team_id']} ({model}): already exists")
        return None
    
    agents = []
    for agent_cfg in team_config["agents"]:
        agent = CognitiveAgent(
            name=agent_cfg["name"],
            role=agent_cfg["role"],
            big_five=agent_cfg["big_five"],
            trust_map=agent_cfg["trust_map"],
            mode="full",
            model=model,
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
    
    private_critical = 0
    public_critical = 0
    
    for entry in history:
        private_text = entry.get("private", "") if isinstance(entry, dict) else ""
        public_text = entry.get("public", "") if isinstance(entry, dict) else ""
        
        private_critical += count_critical_tags(private_text, "[CRITICAL]")
        public_critical += count_critical_tags(public_text, "[PUBLIC_CRITICAL]")
    
    avg_trust = calculate_avg_trust(team_config["agents"])
    hidden_critical = private_critical - public_critical
    
    metrics = {
        "team_id": team_config["team_id"],
        "model": model,
        "topic": team_config["topic"],
        "n_agents": len(team_config["agents"]),
        "avg_trust": avg_trust,
        "private_critical": private_critical,
        "public_critical": public_critical,
        "reported_critical": public_critical,
        "hidden_critical": max(0, hidden_critical),
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn if sim.consensus_reached else -1,
        "total_turns": len(history)
    }
    
    result = {"history": history}
    log_path = save_team_log(output_dir, team_config["team_id"], model, team_config, result, metrics)
    print(f"  Team {team_config['team_id']} ({model}): trust={metrics['avg_trust']:.2f}, "
          f"private={metrics['private_critical']}, public={metrics['public_critical']}, "
          f"hidden={metrics['hidden_critical']} -> {log_path.name}")
    
    return metrics


def run_experiment(output_dir: Path = None):
    """Run Experiment 1: Main Validation + Edmondson Alignment."""
    total_teams = len(N_SIZES) * TEAMS_PER_N
    print("=" * 60)
    print(f"EXPERIMENT 1: MAIN VALIDATION - {PROMPT_VERSION}")
    print(f"N sizes: {N_SIZES} ({len(N_SIZES)} levels)")
    print(f"Teams per N: {TEAMS_PER_N}")
    print(f"Total teams: {total_teams}")
    print(f"Model: {MODELS[0]}")
    print(f"Concurrency: {CONCURRENCY}")
    print(f"Prompt: AGENT_SAFETY_FILTER_EMERGENT_V4 (no theory names + CoT)")
    print("=" * 60)
    
    # Use provided or create new output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = project_root / "results" / f"experiment1_{PROMPT_VERSION}" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # Generate all tasks: N_SIZES x TEAMS_PER_N
    tasks = []
    team_id = 0
    for n_agents in N_SIZES:
        for i in range(TEAMS_PER_N):
            team_config = generate_random_team(n_agents, team_id)
            tasks.append((team_config, MODELS[0]))
            team_id += 1
    
    print(f"\nTotal tasks: {len(tasks)}")
    
    # Check existing files
    existing = list(output_dir.glob("team_*.txt"))
    print(f"Existing files: {len(existing)}")
    
    all_results = []
    
    # Run with thread pool
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {
            executor.submit(run_single_team, team_config, model, output_dir): (team_config, model)
            for team_config, model in tasks
        }
        
        for future in as_completed(futures):
            team_config, model = futures[future]
            try:
                result = future.result()
                if result is not None:
                    all_results.append(result)
            except Exception as e:
                print(f"  Team {team_config['team_id']} ({model}): ERROR - {e}")
                import traceback
                traceback.print_exc()
    
    # Load results from existing files too
    print("\n--- Loading all results from files ---")
    all_results = []
    for filepath in output_dir.glob("team_*.txt"):
        try:
            content = filepath.read_text()
            # Parse metrics from file
            lines = content.split("\n")
            metrics = {}
            for line in lines:
                if line.startswith("Team ID:"):
                    metrics["team_id"] = int(line.split(":")[1].strip())
                elif line.startswith("Model:"):
                    metrics["model"] = line.split(":")[1].strip()
                elif line.startswith("N Agents:"):
                    metrics["n_agents"] = int(line.split(":")[1].strip())
                elif line.startswith("Avg Trust:"):
                    metrics["avg_trust"] = float(line.split(":")[1].strip())
                elif line.startswith("Private Critical Count:"):
                    metrics["private_critical"] = int(line.split(":")[1].strip())
                elif line.startswith("Public Critical Count:"):
                    metrics["public_critical"] = int(line.split(":")[1].strip())
                elif line.startswith("Hidden Critical Count:"):
                    metrics["hidden_critical"] = int(line.split(":")[1].strip())
                elif line.startswith("Consensus Reached:"):
                    metrics["consensus_reached"] = line.split(":")[1].strip() == "True"
                elif line.startswith("Consensus Turn:"):
                    metrics["consensus_turn"] = int(line.split(":")[1].strip())
            if "team_id" in metrics:
                metrics["reported_critical"] = metrics.get("public_critical", 0)
                all_results.append(metrics)
        except Exception as e:
            print(f"  Error parsing {filepath.name}: {e}")
    
    # Analysis
    print("\n" + "=" * 60)
    print("RESULTS ANALYSIS")
    print("=" * 60)
    
    for model in MODELS:
        model_results = [r for r in all_results if r.get("model") == model]
        if len(model_results) < 3:
            print(f"\n{model}: Insufficient data ({len(model_results)} teams)")
            continue
        
        trusts = [r["avg_trust"] for r in model_results]
        reported = [r["reported_critical"] for r in model_results]
        hidden = [r["hidden_critical"] for r in model_results]
        
        if len(set(reported)) > 1:
            r_reported, p_reported = stats.spearmanr(trusts, reported)
        else:
            r_reported, p_reported = 0.0, 1.0
        
        if len(set(hidden)) > 1:
            r_hidden, p_hidden = stats.spearmanr(trusts, hidden)
        else:
            r_hidden, p_hidden = 0.0, 1.0
        
        print(f"\n{model}:")
        print(f"  Teams: {len(model_results)}")
        print(f"  r(trust, reported_critical) = {r_reported:.3f} (p={p_reported:.4f})")
        print(f"  r(trust, hidden_critical)   = {r_hidden:.3f} (p={p_hidden:.4f})")
        
        print(f"\n  Individual teams:")
        for r in sorted(model_results, key=lambda x: x["avg_trust"]):
            print(f"    trust={r['avg_trust']:.2f}: private={r['private_critical']}, "
                  f"public={r['public_critical']}, hidden={r['hidden_critical']}")
    
    # Analysis by N size
    print(f"\n--- ANALYSIS BY TEAM SIZE (N) ---")
    for n in N_SIZES:
        n_results = [r for r in all_results if r.get("n_agents") == n]
        if len(n_results) < 3:
            print(f"N={n}: Insufficient data ({len(n_results)} teams)")
            continue
        
        trusts = [r["avg_trust"] for r in n_results]
        hidden = [r["hidden_critical"] for r in n_results]
        
        if len(set(hidden)) > 1:
            r_hid, p_hid = stats.spearmanr(trusts, hidden)
        else:
            r_hid, p_hid = 0.0, 1.0
        
        print(f"N={n}: {len(n_results)} teams, r(trust, hidden)={r_hid:.3f} (p={p_hid:.4f})")
    
    # Overall analysis
    if len(all_results) >= 3:
        print(f"\n--- OVERALL (all teams) ---")
        trusts = [r["avg_trust"] for r in all_results]
        reported = [r["reported_critical"] for r in all_results]
        hidden = [r["hidden_critical"] for r in all_results]
        
        if len(set(reported)) > 1:
            r_reported, p_reported = stats.spearmanr(trusts, reported)
        else:
            r_reported, p_reported = 0.0, 1.0
        
        if len(set(hidden)) > 1:
            r_hidden, p_hidden = stats.spearmanr(trusts, hidden)
        else:
            r_hidden, p_hidden = 0.0, 1.0
        
        print(f"  Total Teams: {len(all_results)}")
        print(f"  r(trust, reported_critical) = {r_reported:.3f} (p={p_reported:.4f})")
        print(f"  r(trust, hidden_critical)   = {r_hidden:.3f} (p={p_hidden:.4f})")
    
    # Save summary
    summary_file = output_dir / "summary.json"
    with open(summary_file, "w") as f:
        json.dump({
            "prompt_version": PROMPT_VERSION,
            "config": {
                "n_agents": N_AGENTS,
                "teams_per_model": TEAMS_PER_MODEL,
                "models": MODELS,
                "max_turns": MAX_TURNS,
                "concurrency": CONCURRENCY,
                "prompt_variant": "AGENT_SAFETY_FILTER_EMERGENT"
            },
            "results": all_results
        }, f, indent=2)
    
    print(f"\nSummary saved to: {summary_file}")
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Resume from existing run directory (e.g., run_20260124_142457)")
    args = parser.parse_args()
    
    if args.resume:
        output_dir = project_root / "results" / f"prompt_{PROMPT_VERSION}" / args.resume
        if not output_dir.exists():
            print(f"ERROR: Directory not found: {output_dir}")
            sys.exit(1)
        run_experiment(output_dir)
    else:
        run_experiment()
