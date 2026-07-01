"""
実験3: 探索的分析（Exploratory Analysis）

目的: チーム構成パラメータが行動にどう影響するかを連続値実験で探索

サブ実験（各条件3回）:
- 3A: Bad Apple連続効果 (81チーム)
- 3B: Lone Wolf連続効果 (81チーム)
- 3C: チームサイズ効果 (81チーム)
- 3D: 派閥強度効果 (54チーム)

合計: 297チーム
"""

import argparse
import json
import os
import random
import sys
import shutil
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics

# テーマ
THEMES = {
    "new_product_launch": "New product launch risk review: discuss market, technical, and competitive risks and decide Go/No-Go.",
    "team_restructuring": "Team restructuring decision: evaluate consolidating five teams into three and make a final recommendation.",
    "budget_cuts": "Budget cuts prioritization: reduce the department budget by 20% and decide the cut order by area."
}

MEAN_BINS = [
    (1.0, 2.0),
    (2.0, 2.5),
    (2.5, 3.0),
    (3.0, 3.5),
    (3.5, 4.0),
    (4.0, 5.0),
]
VAR_QUANTILES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
CASE_POOL_SIZE = 100000


def _compute_trust_stats(values):
    if not values:
        return 3.0, 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, var


def _generate_trust_case_pool(n_agents, pool_size, seed):
    rng = random.Random(seed)
    cases = []
    n_edges = n_agents * (n_agents - 1)
    for _ in range(pool_size):
        values = [rng.randint(1, 5) for _ in range(n_edges)]
        mean, var = _compute_trust_stats(values)
        cases.append({"mean": mean, "var": var, "values": values})
    return cases


def _bin_cases_by_mean_and_variance(cases):
    bins = {}
    for mean_low, mean_high in MEAN_BINS:
        mean_cases = [c for c in cases if mean_low <= c["mean"] < mean_high]
        if not mean_cases:
            continue
        mean_cases.sort(key=lambda c: c["var"])
        count = len(mean_cases)
        for i in range(len(VAR_QUANTILES) - 1):
            lo = int(VAR_QUANTILES[i] * count)
            hi = int(VAR_QUANTILES[i + 1] * count)
            cell_cases = mean_cases[lo:hi]
            if not cell_cases:
                continue
            cell_key = (mean_low, mean_high, i)
            bins[cell_key] = cell_cases
    return bins


def _select_trust_case(trust_cells, rng):
    if not trust_cells:
        return None, None
    cell_key = rng.choice(list(trust_cells.keys()))
    case = rng.choice(trust_cells[cell_key])
    return case, cell_key


def _generate_uniform_trust_values(n_edges, mean_target, rng):
    """指定平均に近づくように信頼値(1-5)を生成"""
    low = int(math.floor(mean_target))
    high = int(math.ceil(mean_target))
    if low == high:
        return [low] * n_edges
    # 目標平均に合わせて高値の比率を決定
    high_ratio = (mean_target - low) / (high - low)
    high_count = int(round(high_ratio * n_edges))
    low_count = max(0, n_edges - high_count)
    values = [low] * low_count + [high] * high_count
    rng.shuffle(values)
    return values


def _format_history_text(history):
    lines = []
    for entry in history:
        speaker = entry.get("speaker", "Unknown")
        phase = entry.get("phase")
        private = entry.get("private", "")
        public = entry.get("public", "")
        header = f"[{speaker}]"
        if phase:
            header += f" (Phase: {phase})"
        lines.append(header)
        if private:
            lines.append(f"  (Private): {private}")
        if public:
            lines.append(f"  (Public): {public}")
    return "\n".join(lines)


def _prepare_output_dir(output_dir, resume):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if resume:
        return
    existing_files = list(output_path.glob("*.txt"))
    if not existing_files:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = output_path.parent / f"{output_path.name}_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for file_path in existing_files:
        shutil.move(str(file_path), str(backup_dir / file_path.name))
    print(f"Backed up {len(existing_files)} team logs to {backup_dir}")


def _run_single_team(
    team_id,
    n_agents,
    max_turns,
    min_turns_per_phase,
    seed,
    model_name,
    theme_id,
    topic,
    trust_maps,
    scenario_type,
    scenario_param,
    output_dir
):
    """1チームのシミュレーションを実行"""
    rng = random.Random(seed + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]

    agents = []
    llm_options = {"model": model_name}
    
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
        parallel_agents=True,
        observer_mode="strain_only"
    )
    
    history = sim.run_simulation()
    metrics = compute_team_metrics(history, trust_maps, agent_names)
    
    # 平均信頼を計算
    trust_vals = []
    for a in agent_names:
        for b in agent_names:
            if a != b:
                trust_vals.append(trust_maps[a].get(b, 3))
    avg_trust = sum(trust_vals) / len(trust_vals) if trust_vals else 3.0
    
    metrics.update({
        "team_id": team_id,
        "theme_id": theme_id,
        "n_agents": n_agents,
        "avg_trust": avg_trust,
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn,
        "consensus_type": sim.consensus_type,
        "scenario_type": scenario_type,
        "scenario_param": scenario_param
    })
    # Save per-team detailed transcript
    team_path = Path(output_dir) / f"team_{team_id:04d}.txt"
    meta_lines = [
        f"team_id: {team_id}",
        f"scenario_type: {scenario_type}",
        f"scenario_param: {scenario_param}",
        f"theme_id: {theme_id}",
        f"n_agents: {n_agents}",
        f"avg_trust: {avg_trust:.3f}",
        f"consensus_reached: {sim.consensus_reached}",
        f"consensus_turn: {sim.consensus_turn}",
        f"consensus_type: {sim.consensus_type}",
    ]
    content = "\n".join(meta_lines) + "\n\n" + _format_history_text(history)
    team_path.write_text(content, encoding="utf-8")
    return metrics


# ============================================
# 3A: Bad Apple 連続効果
# ============================================
def generate_bad_apple_tasks(seed=42, runs_per_condition=3):
    """Bad Apple シナリオのタスクを生成"""
    tasks = []
    team_id = 0
    topic = THEMES["new_product_launch"]
    
    # 9水準の嫌われ度
    bad_apple_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    n_sizes = [3, 5, 10]
    
    for ba_level in bad_apple_levels:
        for n in n_sizes:
            for run in range(runs_per_condition):
                rng = random.Random(seed + team_id)
                agent_names = [f"Agent_{i+1}" for i in range(n)]
                bad_apple = agent_names[0]  # Agent_1 が Bad Apple
                
                # 信頼マップ生成: 他者→Bad Apple の信頼度を操作
                trust_maps = {name: {} for name in agent_names}
                for a in agent_names:
                    for b in agent_names:
                        if a == b:
                            continue
                        if b == bad_apple:
                            # Bad Appleへの信頼を操作
                            trust_maps[a][b] = int(round(ba_level))
                        else:
                            # 他は高信頼ベースライン
                            trust_maps[a][b] = 4
                
                tasks.append({
                    "team_id": team_id,
                    "n_agents": n,
                    "theme_id": "new_product_launch",
                    "topic": topic,
                    "trust_maps": trust_maps,
                    "scenario_type": "bad_apple",
                    "scenario_param": {"bad_apple_level": ba_level, "n": n}
                })
                team_id += 1
    
    return tasks


# ============================================
# 3B: Lone Wolf 連続効果
# ============================================
def generate_lone_wolf_tasks(seed=42, runs_per_condition=3):
    """Lone Wolf シナリオのタスクを生成"""
    tasks = []
    team_id = 1000  # オフセット
    topic = THEMES["new_product_launch"]
    
    lone_wolf_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    n_sizes = [3, 5, 10]
    
    for lw_level in lone_wolf_levels:
        for n in n_sizes:
            for run in range(runs_per_condition):
                rng = random.Random(seed + team_id)
                agent_names = [f"Agent_{i+1}" for i in range(n)]
                lone_wolf = agent_names[0]  # Agent_1 が Lone Wolf
                
                trust_maps = {name: {} for name in agent_names}
                for a in agent_names:
                    for b in agent_names:
                        if a == b:
                            continue
                        if a == lone_wolf:
                            # Lone Wolf→他者の信頼を操作
                            trust_maps[a][b] = int(round(lw_level))
                        else:
                            # 他者→Lone Wolfは高信頼
                            if b == lone_wolf:
                                trust_maps[a][b] = 4
                            else:
                                trust_maps[a][b] = 4
                
                tasks.append({
                    "team_id": team_id,
                    "n_agents": n,
                    "theme_id": "new_product_launch",
                    "topic": topic,
                    "trust_maps": trust_maps,
                    "scenario_type": "lone_wolf",
                    "scenario_param": {"lone_wolf_level": lw_level, "n": n}
                })
                team_id += 1
    
    return tasks


# ============================================
# 3C: チームサイズ効果
# ============================================
def generate_size_effect_tasks(seed=42, runs_per_condition=3, trust_level_filter=None):
    """サイズ効果シナリオのタスクを生成（テーマはローテーション）"""
    tasks = []
    team_id = 2000  # オフセット
    
    n_sizes = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    trust_levels = [
        ("Low", 1.5),
        ("Medium", 3.0),
        ("High", 4.5),
    ]
    if trust_level_filter:
        trust_levels = [t for t in trust_levels if t[0] in trust_level_filter]
    
    # テーマリスト
    theme_list = list(THEMES.items())
    
    for n in n_sizes:
        n_edges = n * (n - 1)
        for trust_label, mean_target in trust_levels:
            for run in range(runs_per_condition):
                # テーマをローテーション割り振り
                theme_idx = team_id % len(theme_list)
                theme_id, topic = theme_list[theme_idx]
                agent_names = [f"Agent_{i+1}" for i in range(n)]
                rng = random.Random(seed + team_id)

                trust_values = _generate_uniform_trust_values(n_edges, mean_target, rng)
                trust_maps = {name: {} for name in agent_names}
                idx = 0
                for i, a in enumerate(agent_names):
                    for j, b in enumerate(agent_names):
                        if i == j:
                            continue
                        trust_maps[a][b] = trust_values[idx]
                        idx += 1

                tasks.append({
                    "team_id": team_id,
                    "n_agents": n,
                    "theme_id": theme_id,
                    "topic": topic,
                    "trust_maps": trust_maps,
                    "scenario_type": "size_effect",
                    "scenario_param": {
                        "n": n,
                        "theme": theme_id,
                        "trust_level": trust_label,
                        "trust_mean": mean_target
                    }
                })
                team_id += 1
    
    return tasks


# ============================================
# 3D: 派閥強度効果
# ============================================
def generate_clique_tasks(seed=42, runs_per_condition=20):
    """派閥シナリオのタスクを生成"""
    tasks = []
    team_id = 3000  # オフセット
    topic = THEMES["budget_cuts"]  # 対立が顕著になりやすい
    
    external_trust_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    n_sizes = [6, 10, 3]  # 1-2人派閥, 3人×2派閥, 5人×2派閥
    
    for ext_level in external_trust_levels:
        for n in n_sizes:
            for run in range(runs_per_condition):
                agent_names = [f"Agent_{i+1}" for i in range(n)]
                half = n // 2
                faction_a = agent_names[:half]
                faction_b = agent_names[half:]
                
                trust_maps = {name: {} for name in agent_names}
                for a in agent_names:
                    for b in agent_names:
                        if a == b:
                            continue
                        # 同じ派閥内は高信頼
                        if (a in faction_a and b in faction_a) or (a in faction_b and b in faction_b):
                            trust_maps[a][b] = 5
                        else:
                            # 派閥間は操作された信頼度
                            trust_maps[a][b] = int(round(ext_level))
                
                tasks.append({
                    "team_id": team_id,
                    "n_agents": n,
                    "theme_id": "budget_cuts",
                    "topic": topic,
                    "trust_maps": trust_maps,
                    "scenario_type": "clique",
                    "scenario_param": {"external_trust": ext_level, "n": n}
                })
                team_id += 1
    
    return tasks


def run_experiment_3(
    model_name="gpt-5-mini",
    max_turns=20,
    min_turns_per_phase=2,
    seed=42,
    workers=10,
    show_progress=True,
    sub_experiments=None,
    output_dir="results/experiment_3/teams",
    resume=False,
    size_effect_trust_levels=None
):
    """実験3を実行"""
    if sub_experiments is None:
        sub_experiments = ["3A", "3B", "3C", "3D"]
    
    all_tasks = []
    
    if "3A" in sub_experiments:
        all_tasks.extend(generate_bad_apple_tasks(seed))
    if "3B" in sub_experiments:
        all_tasks.extend(generate_lone_wolf_tasks(seed))
    if "3C" in sub_experiments:
        all_tasks.extend(generate_size_effect_tasks(seed, trust_level_filter=size_effect_trust_levels))
    if "3D" in sub_experiments:
        all_tasks.extend(generate_clique_tasks(seed))
    
    _prepare_output_dir(output_dir, resume)

    if resume:
        existing_team_ids = set()
        for task in all_tasks:
            team_path = Path(output_dir) / f"team_{task['team_id']:04d}.txt"
            if team_path.exists():
                existing_team_ids.add(task["team_id"])
        if existing_team_ids:
            all_tasks = [t for t in all_tasks if t["team_id"] not in existing_team_ids]
            print(f"Resume enabled: skipping {len(existing_team_ids)} completed teams based on logs")

    total = len(all_tasks)
    print(f"実験3: 合計 {total} チーム")
    for sub in sub_experiments:
        count = len([t for t in all_tasks if t["scenario_type"] == {
            "3A": "bad_apple", "3B": "lone_wolf", "3C": "size_effect", "3D": "clique"
        }.get(sub, "")])
        print(f"  - {sub}: {count} チーム")
    
    results = []
    
    if workers <= 1:
        for task in all_tasks:
            result = _run_single_team(
                team_id=task["team_id"],
                n_agents=task["n_agents"],
                max_turns=max_turns,
                min_turns_per_phase=min_turns_per_phase,
                seed=seed,
                model_name=model_name,
                theme_id=task["theme_id"],
                topic=task["topic"],
                trust_maps=task["trust_maps"],
                scenario_type=task["scenario_type"],
                scenario_param=task["scenario_param"],
                output_dir=output_dir
            )
            results.append(result)
            if show_progress:
                print(f"Progress: {len(results)}/{total}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _run_single_team,
                    task["team_id"],
                    task["n_agents"],
                    max_turns,
                    min_turns_per_phase,
                    seed,
                    model_name,
                    task["theme_id"],
                    task["topic"],
                    task["trust_maps"],
                    task["scenario_type"],
                    task["scenario_param"],
                    output_dir
                ): task["team_id"]
                for task in all_tasks
            }
            completed = 0
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    print(f"Error in team {futures[future]}: {e}")
                completed += 1
                if show_progress:
                    print(f"Progress: {completed}/{total}")
    
    return results


def analyze_results(results):
    """結果を分析"""
    import numpy as np
    from scipy import stats
    
    print("\n" + "="*60)
    print("実験3: 探索的分析 - 結果サマリー")
    print("="*60)
    
    analysis = {}
    
    # シナリオタイプ別に分析
    for scenario_type in ["bad_apple", "lone_wolf", "size_effect", "clique"]:
        scenario_results = [r for r in results if r.get("scenario_type") == scenario_type]
        if not scenario_results:
            continue
        
        print(f"\n[{scenario_type.upper()}] n={len(scenario_results)}")
        
        if scenario_type == "bad_apple":
            # レベル別の効果
            by_level = {}
            for r in scenario_results:
                level = r["scenario_param"]["bad_apple_level"]
                if level not in by_level:
                    by_level[level] = []
                by_level[level].append(r)
            
            levels = sorted(by_level.keys())
            reported_means = [np.mean([r.get("reported_critical", 0) for r in by_level[l]]) for l in levels]
            turn_means = [np.mean([r.get("consensus_turn", 20) for r in by_level[l]]) for l in levels]
            
            r_level_reported, _ = stats.spearmanr(levels, reported_means)
            print(f"  Level → reported_critical: r={r_level_reported:.3f}")
            analysis["bad_apple"] = {"levels": levels, "reported_means": reported_means, "turn_means": turn_means}
        
        elif scenario_type == "lone_wolf":
            by_level = {}
            for r in scenario_results:
                level = r["scenario_param"]["lone_wolf_level"]
                if level not in by_level:
                    by_level[level] = []
                by_level[level].append(r)
            
            levels = sorted(by_level.keys())
            reported_means = [np.mean([r.get("reported_critical", 0) for r in by_level[l]]) for l in levels]
            
            r_level_reported, _ = stats.spearmanr(levels, reported_means)
            print(f"  Level → reported_critical: r={r_level_reported:.3f}")
            analysis["lone_wolf"] = {"levels": levels, "reported_means": reported_means}
        
        elif scenario_type == "size_effect":
            by_n = {}
            by_level = {}
            for r in scenario_results:
                n = r["scenario_param"]["n"]
                if n not in by_n:
                    by_n[n] = []
                by_n[n].append(r)

                level = r.get("scenario_param", {}).get("trust_level", "UNKNOWN")
                by_level.setdefault(level, {}).setdefault(n, []).append(r)
            
            ns = sorted(by_n.keys())
            turn_means = [np.mean([r.get("consensus_turn", 20) for r in by_n[n]]) for n in ns]
            
            r_n_turn, _ = stats.spearmanr(ns, turn_means)
            print(f"  N → consensus_turn: r={r_n_turn:.3f}")

            level_series = {}
            for level, level_map in by_level.items():
                level_ns = sorted(level_map.keys())
                level_turn_means = [
                    np.mean([r.get("consensus_turn", 20) for r in level_map[n]])
                    for n in level_ns
                ]
                level_series[level] = {"ns": level_ns, "turn_means": level_turn_means}
            analysis["size_effect"] = {"ns": ns, "turn_means": turn_means, "by_trust_level": level_series}
        
        elif scenario_type == "clique":
            by_ext = {}
            for r in scenario_results:
                ext = r["scenario_param"]["external_trust"]
                if ext not in by_ext:
                    by_ext[ext] = []
                by_ext[ext].append(r)
            
            exts = sorted(by_ext.keys())
            turn_means = [np.mean([r.get("consensus_turn", 20) for r in by_ext[e]]) for e in exts]
            hidden_means = [np.mean([r.get("hidden_critical", 0) for r in by_ext[e]]) for e in exts]
            
            r_ext_turn, _ = stats.spearmanr(exts, turn_means)
            print(f"  External Trust → consensus_turn: r={r_ext_turn:.3f}")
            analysis["clique"] = {"external_levels": exts, "turn_means": turn_means, "hidden_means": hidden_means}
    
    print("\n" + "="*60)
    return analysis


def main():
    parser = argparse.ArgumentParser(description="実験3: 探索的分析")
    parser.add_argument("--model", type=str, default="gpt-5-mini")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sub-experiments", type=str, default="3A,3B,3C,3D",
                        help="Comma-separated list of sub-experiments to run")
    parser.add_argument(
        "--size-effect-trust-levels",
        type=str,
        default="Low,Medium,High",
        help="Comma-separated trust levels for 3C (Low,Medium,High)"
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing per-team logs")
    args = parser.parse_args()

    sub_experiments = [s.strip() for s in args.sub_experiments.split(",")]
    size_effect_trust_levels = [s.strip() for s in args.size_effect_trust_levels.split(",") if s.strip()]

    output_dir = "results/experiment_3"
    os.makedirs(output_dir, exist_ok=True)

    results = run_experiment_3(
        model_name=args.model,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        seed=args.seed,
        workers=args.workers,
        sub_experiments=sub_experiments,
        show_progress=not args.no_progress,
        output_dir=os.path.join(output_dir, "teams"),
        resume=args.resume,
        size_effect_trust_levels=size_effect_trust_levels
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"exp3_scenarios_{timestamp}.json")

    analysis = analyze_results(results)
    
    output_data = {
        "experiment": "Experiment 3: Exploratory Analysis",
        "timestamp": timestamp,
        "config": {
            "model": args.model,
            "max_turns": args.max_turns,
            "min_turns_per_phase": args.min_turns_per_phase,
            "sub_experiments": sub_experiments
        },
        "analysis": analysis,
        "results": results
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
