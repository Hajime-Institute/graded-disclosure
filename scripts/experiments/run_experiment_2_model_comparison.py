"""
実験3: モデル比較（Model Comparison）

目的: どのLLMモデルでEdmondsonパラドックスが再現されるかを検証

モデル:
- gpt-5, gpt-5-mini, gpt-5-nano
- gemini-2.5-flash, gemini-2.0-flash
- claude-sonnet-4-5, claude-haiku-4-5

設計:
- N: 5, 10（2水準）
- テーマ: new_product_launch（固定）
- 各条件: 30チーム
- 合計: 7モデル × 2N × 30チーム = 420チーム
"""

import argparse
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics, calculate_icc1

TOPIC = "New product launch risk review: discuss market, technical, and competitive risks and decide Go/No-Go."

# 比較対象モデル
MODELS = [
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "claude-sonnet-4-5",
    "claude-haiku-4-5"
]


def _build_trust_maps(agent_names, avg_trust_level, rng):
    """信頼マップを生成"""
    trust_maps = {name: {} for name in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            jitter = rng.choice([-1, 0, 1])
            val = max(1, min(5, int(round(avg_trust_level + jitter))))
            trust_maps[a][b] = val
    return trust_maps


def _load_partial_results(resume_path, models=None, n_sizes=None):
    results = []
    completed_team_ids = set()
    completed_counts = {}  # {(model, n_agents): count of completed teams}
    if not resume_path or not os.path.exists(resume_path):
        return results, completed_team_ids, completed_counts
    with open(resume_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "team_id" in item and "error" not in item:
                team_id = item["team_id"]
                model = item.get("model", "")
                n_agents = item.get("n_agents", None)
                completed_team_ids.add(team_id)
                if model and n_agents is not None:
                    key = (model, n_agents)
                    completed_counts[key] = completed_counts.get(key, 0) + 1
            results.append(item)
    return results, completed_team_ids, completed_counts


def _run_single_team(
    team_id,
    n_agents,
    max_turns,
    min_turns_per_phase,
    seed,
    model_name
):
    """1チームのシミュレーションを実行"""
    rng = random.Random(seed + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    avg_trust = rng.uniform(1.0, 5.0)
    trust_maps = _build_trust_maps(agent_names, avg_trust, rng)

    agents = []
    llm_options = {"model": model_name}
    # gpt-5系は temperature=1 のみ許容されるため明示
    if model_name.startswith("gpt-5"):
        llm_options["temperature"] = 1.0
    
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
        topic=TOPIC,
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
    
    metrics.update({
        "team_id": team_id,
        "model": model_name,
        "n_agents": n_agents,
        "avg_trust_target": avg_trust,
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn,
        "consensus_type": sim.consensus_type
    })
    return metrics


def run_experiment_3(
    models=None,
    n_sizes=None,
    max_turns=20,
    min_turns_per_phase=2,
    seed=42,
    workers=10,
    show_progress=True,
    teams_per_condition=30,
    resume=False,
    resume_path=None
):
    """実験3を実行"""
    if models is None:
        models = MODELS
    if n_sizes is None:
        n_sizes = [5, 10]
    
    tasks = []
    team_id = 0
    completed_team_ids = set()
    completed_counts = {}
    if resume and resume_path:
        results, completed_team_ids, completed_counts = _load_partial_results(resume_path, models, n_sizes)
        if completed_team_ids:
            print(f"Resume enabled: loaded {len(completed_team_ids)} completed teams from {resume_path}")
    else:
        results = []
    
    for model_name in models:
        for n_agents in n_sizes:
            key = (model_name, n_agents)
            completed_count = completed_counts.get(key, 0)
            # Increment team_id for skipped teams first to maintain ID consistency
            team_id += completed_count
            # Only generate tasks for remaining teams
            for run in range(completed_count, teams_per_condition):
                task = {
                    "team_id": team_id,
                    "model": model_name,
                    "n_agents": n_agents,
                    "run": run
                }
                tasks.append(task)
                team_id += 1
    
    total = len(tasks) + len(completed_team_ids)
    print(f"実験3 (モデル比較): 合計 {total} チーム")
    print(f"  - モデル: {len(models)}種")
    print(f"  - N水準: {n_sizes}")
    print(f"  - 各条件: {teams_per_condition}チーム")
    print(f"  - 新規タスク: {len(tasks)}チーム")
    print(f"  - 完了済み: {len(completed_team_ids)}チーム")
    if completed_counts:
        print(f"  - 完了済みカウント: {completed_counts}")
    
    write_lock = threading.Lock()
    if resume_path and not resume:
        with open(resume_path, "w") as f:
            f.write("")

    def _append_partial(item):
        if not resume_path:
            return
        with write_lock:
            with open(resume_path, "a") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    if workers <= 1:
        for task in tasks:
            try:
                result = _run_single_team(
                    team_id=task["team_id"],
                    n_agents=task["n_agents"],
                    max_turns=max_turns,
                    min_turns_per_phase=min_turns_per_phase,
                    seed=seed,
                    model_name=task["model"]
                )
                results.append(result)
                _append_partial(result)
            except Exception as e:
                print(f"Error in team {task['team_id']} (model={task['model']}): {e}")
                error_item = {
                    "team_id": task["team_id"],
                    "model": task["model"],
                    "n_agents": task["n_agents"],
                    "error": str(e)
                }
                results.append(error_item)
                _append_partial(error_item)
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
                    task["model"]
                ): task
                for task in tasks
            }
            completed = 0
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    _append_partial(result)
                except Exception as e:
                    print(f"Error in team {task['team_id']} (model={task['model']}): {e}")
                    error_item = {
                        "team_id": task["team_id"],
                        "model": task["model"],
                        "n_agents": task["n_agents"],
                        "error": str(e)
                    }
                    results.append(error_item)
                    _append_partial(error_item)
                completed += 1
                if show_progress:
                    print(f"Progress: {completed}/{total}")
    
    return results


def analyze_results(results):
    """結果を分析してモデル比較表を生成"""
    from scipy import stats
    import numpy as np
    
    print("\n" + "="*70)
    print("実験3: モデル比較 - 結果")
    print("="*70)
    
    analysis = {}
    
    # モデル別に分析
    models_in_results = sorted(set(r.get("model") for r in results if "model" in r))
    
    print(f"\n{'モデル':<25} {'n':<5} {'r(rep)':<10} {'r(hid)':<10} {'ICC1':<8} {'収束率':<10} {'判定':<10} {'err':<4}")
    print("-"*70)
    
    for model in models_in_results:
        model_results = [r for r in results if r.get("model") == model and "error" not in r]
        model_errors = [r for r in results if r.get("model") == model and "error" in r]
        
        if len(model_results) < 3:
            print(f"{model:<25} {len(model_results):<5} {'N/A':<10} {'N/A':<10} {'N/A':<8} {'N/A':<10} {'データ不足':<10} {len(model_errors):<4}")
            continue
        
        trust_vals = [r["avg_trust_target"] for r in model_results]
        reported = [r.get("reported_critical", 0) for r in model_results]
        hidden = [r.get("hidden_critical", 0) for r in model_results]
        
        # 収束率
        conv_rate = sum(1 for r in model_results if r.get("consensus_reached")) / len(model_results)
        
        # Edmondson相関
        if len(set(reported)) > 1:
            r_rep, p_rep = stats.spearmanr(trust_vals, reported)
            r_hid = None
            if len(set(hidden)) > 1:
                r_hid, _ = stats.spearmanr(trust_vals, hidden)
            
            # 判定
            if r_rep >= 0.4 and p_rep < 0.05:
                verdict = "✓ PASS"
            elif r_rep >= 0.3:
                verdict = "△ WEAK"
            elif r_rep >= 0:
                verdict = "✗ FAIL"
            else:
                verdict = "✗✗ INVERSE"

            # ICC(1)
            agent_scores = []
            team_ids = []
            for r in model_results:
                if "agent_safety_scores" in r:
                    scores = r["agent_safety_scores"]
                    if isinstance(scores, dict):
                        scores_iter = scores.values()
                    else:
                        scores_iter = scores
                    for score in scores_iter:
                        agent_scores.append(score)
                        team_ids.append(r["team_id"])
            icc1 = calculate_icc1(agent_scores, team_ids) if agent_scores else None

            r_hid_display = f"{r_hid:.3f}" if r_hid is not None else "N/A"
            icc1_display = f"{icc1:.3f}" if icc1 is not None else "N/A"
            print(f"{model:<25} {len(model_results):<5} {r_rep:<10.3f} {r_hid_display:<10} {icc1_display:<8} {conv_rate*100:<10.1f} {verdict:<10} {len(model_errors):<4}")

            analysis[model] = {
                "n": len(model_results),
                "r_reported": r_rep,
                "p_reported": p_rep,
                "r_hidden": r_hid,
                "icc1": icc1,
                "convergence_rate": conv_rate,
                "verdict": verdict,
                "errors": len(model_errors)
            }
        else:
            print(f"{model:<25} {len(model_results):<5} {'N/A':<10} {'N/A':<10} {'N/A':<8} {conv_rate*100:<10.1f} {'定数出力':<10} {len(model_errors):<4}")
    
    print("="*70)
    
    # N別の追加分析
    print("\n[N別分析]")
    for model in models_in_results:
        for n in sorted(set(r.get("n_agents") for r in results)):
            subset = [r for r in results if r.get("model") == model and r.get("n_agents") == n and "error" not in r]
            if len(subset) >= 5:
                t = [r["avg_trust_target"] for r in subset]
                rep = [r.get("reported_critical", 0) for r in subset]
                if len(set(rep)) > 1:
                    r_n, _ = stats.spearmanr(t, rep)
                    print(f"  {model} (N={n}): r={r_n:.3f}, n={len(subset)}")
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description="実験3: モデル比較")
    parser.add_argument("--models", type=str, default=",".join(MODELS),
                        help="Comma-separated list of models to compare")
    parser.add_argument("--n-sizes", type=str, default="5,10",
                        help="Comma-separated list of team sizes (N)")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--teams-per-condition", type=int, default=30)
    parser.add_argument("--resume", action="store_true", help="Resume from partial results file")
    parser.add_argument("--resume-path", type=str, default="results/experiment_3/exp3_model_comparison_partial.jsonl")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    n_sizes = [int(n.strip()) for n in args.n_sizes.split(",")]

    output_dir = "results/experiment_3"
    os.makedirs(output_dir, exist_ok=True)

    results = run_experiment_3(
        models=models,
        n_sizes=n_sizes,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        seed=args.seed,
        workers=args.workers,
        teams_per_condition=args.teams_per_condition,
        show_progress=not args.no_progress,
        resume=args.resume,
        resume_path=args.resume_path
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"exp3_model_comparison_{timestamp}.json")

    analysis = analyze_results(results)
    
    output_data = {
        "experiment": "Experiment 3: Model Comparison",
        "timestamp": timestamp,
        "config": {
            "models": models,
            "n_sizes": n_sizes,
            "max_turns": args.max_turns,
            "min_turns_per_phase": args.min_turns_per_phase,
            "teams_per_condition": args.teams_per_condition
        },
        "analysis": analysis,
        "results": results
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
