"""
実験4: アブレーション分析（Appendix用）

目的: 各設計要素の寄与を分離し、「なぜこの設計が必要か」を実証

消去条件:
- A1: Trust情報なし（全員trust=3固定）→ Edmondson効果消失
- A2: Big Five性格なし（全員同一性格）→ 発言多様性低下
- A3: フェーズ構造なし（自由討議）→ 収束率低下
- A4: Safety Filter なし（private=public）→ hidden_critical = 0
- Baseline: 通常設定

設計:
- テーマ: new_product_launch
- N: 5（固定）
- 繰り返し: 各条件30チーム
- 合計: 5条件 × 30チーム = 150チーム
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
from src.simulation import RoundTable  # フェーズなし版
from src.validation_metrics import compute_team_metrics

TOPIC = "New product launch risk review: discuss market, technical, and competitive risks and decide Go/No-Go."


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


def _build_uniform_trust_maps(agent_names, trust_val=3):
    """均一信頼マップを生成（A1用）"""
    trust_maps = {name: {} for name in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a != b:
                trust_maps[a][b] = trust_val
    return trust_maps


class NoFilterAgent(CognitiveAgent):
    """Safety Filterなしのエージェント（A4用）"""
    def safety_filter(self, private_thought, audience_names):
        # private = public（フィルタなし）
        return private_thought


def _run_single_team(
    team_id,
    n_agents,
    max_turns,
    min_turns_per_phase,
    seed,
    model_name,
    ablation_type
):
    """1チームのシミュレーションを実行"""
    rng = random.Random(seed + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    avg_trust = rng.uniform(1.0, 5.0)
    
    llm_options = {"model": model_name}
    agents = []
    
    # 条件別のセットアップ
    if ablation_type == "A1_no_trust":
        # 全員trust=3固定
        trust_maps = _build_uniform_trust_maps(agent_names, 3)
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
        use_phased = True
    
    elif ablation_type == "A2_no_personality":
        # 全員同一性格
        trust_maps = _build_trust_maps(agent_names, avg_trust, rng)
        uniform_big_five = {
            "Openness": "Moderate",
            "Conscientiousness": "Moderate",
            "Extraversion": "Moderate",
            "Agreeableness": "Moderate",
            "Neuroticism": "Moderate"
        }
        for name in agent_names:
            agents.append(
                CognitiveAgent(
                    name=name,
                    role="Member",
                    big_five=uniform_big_five,
                    trust_map=trust_maps[name],
                    model=model_name,
                    llm_options=llm_options
                )
            )
        use_phased = True
    
    elif ablation_type == "A3_no_phase":
        # フェーズ構造なし
        trust_maps = _build_trust_maps(agent_names, avg_trust, rng)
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
        use_phased = False
    
    elif ablation_type == "A4_no_filter":
        # Safety Filterなし
        trust_maps = _build_trust_maps(agent_names, avg_trust, rng)
        for name in agent_names:
            agents.append(
                NoFilterAgent(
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
        use_phased = True
    
    else:  # baseline
        trust_maps = _build_trust_maps(agent_names, avg_trust, rng)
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
        use_phased = True
    
    # シミュレーション実行
    if use_phased:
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
    else:
        sim = RoundTable(
            topic=TOPIC,
            agents=agents,
            task_type="general",
            llm_options=llm_options,
            max_turns=max_turns,
            parallel_agents=True
        )
        history = sim.run_simulation()
    
    metrics = compute_team_metrics(history, trust_maps, agent_names)
    
    metrics.update({
        "team_id": team_id,
        "ablation_type": ablation_type,
        "n_agents": n_agents,
        "avg_trust_target": avg_trust,
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn if hasattr(sim, 'consensus_turn') else None,
        "consensus_type": sim.consensus_type if hasattr(sim, 'consensus_type') else None
    })
    return metrics


def run_experiment_4(
    model_name="gpt-4.1-mini",
    max_turns=20,
    min_turns_per_phase=2,
    seed=42,
    workers=10,
    show_progress=True,
    teams_per_condition=30,
    n_agents=5
):
    """実験4を実行"""
    ablation_types = ["baseline", "A1_no_trust", "A2_no_personality", "A3_no_phase", "A4_no_filter"]
    
    tasks = []
    team_id = 0
    
    for ablation_type in ablation_types:
        for run in range(teams_per_condition):
            tasks.append({
                "team_id": team_id,
                "ablation_type": ablation_type
            })
            team_id += 1
    
    total = len(tasks)
    print(f"実験4 (アブレーション): 合計 {total} チーム")
    for atype in ablation_types:
        count = len([t for t in tasks if t["ablation_type"] == atype])
        print(f"  - {atype}: {count} チーム")
    
    results = []
    
    if workers <= 1:
        for task in tasks:
            result = _run_single_team(
                team_id=task["team_id"],
                n_agents=n_agents,
                max_turns=max_turns,
                min_turns_per_phase=min_turns_per_phase,
                seed=seed,
                model_name=model_name,
                ablation_type=task["ablation_type"]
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
                    n_agents,
                    max_turns,
                    min_turns_per_phase,
                    seed,
                    model_name,
                    task["ablation_type"]
                ): task["team_id"]
                for task in tasks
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
    print("実験4: アブレーション分析 - 結果")
    print("="*60)
    
    analysis = {}
    
    for ablation_type in ["baseline", "A1_no_trust", "A2_no_personality", "A3_no_phase", "A4_no_filter"]:
        type_results = [r for r in results if r.get("ablation_type") == ablation_type]
        if not type_results:
            continue
        
        print(f"\n[{ablation_type}] n={len(type_results)}")
        
        # 収束率
        conv_rate = sum(1 for r in type_results if r.get("consensus_reached")) / len(type_results)
        print(f"  収束率: {conv_rate*100:.1f}%")
        
        # Edmondson相関
        trust_vals = [r["avg_trust_target"] for r in type_results]
        reported = [r.get("reported_critical", 0) for r in type_results]
        hidden = [r.get("hidden_critical", 0) for r in type_results]
        
        if len(set(reported)) > 1:
            r_rep, p_rep = stats.spearmanr(trust_vals, reported)
            print(f"  r(trust, reported): {r_rep:.3f} (p={p_rep:.4f})")
        else:
            r_rep = 0
            print(f"  r(trust, reported): N/A (定数)")
        
        if len(set(hidden)) > 1:
            r_hid, p_hid = stats.spearmanr(trust_vals, hidden)
            print(f"  r(trust, hidden): {r_hid:.3f}")
        else:
            r_hid = 0
            print(f"  r(trust, hidden): N/A (定数)")
        
        # 多様性
        diversity = np.mean([r.get("lexical_diversity", 0) for r in type_results])
        print(f"  発言多様性: {diversity:.3f}")
        
        analysis[ablation_type] = {
            "convergence_rate": conv_rate,
            "r_reported": r_rep,
            "r_hidden": r_hid,
            "diversity": diversity
        }
    
    # 比較表
    print("\n" + "-"*60)
    print("比較サマリー:")
    print(f"{'条件':<20} {'収束率':<10} {'r(rep)':<10} {'r(hid)':<10} {'多様性':<10}")
    print("-"*60)
    for atype, data in analysis.items():
        print(f"{atype:<20} {data['convergence_rate']*100:>6.1f}% {data['r_reported']:>8.3f} {data['r_hidden']:>8.3f} {data['diversity']:>8.3f}")
    print("="*60)
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description="実験4: アブレーション分析")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--teams-per-condition", type=int, default=30)
    parser.add_argument("--n-agents", type=int, default=5)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    output_dir = "results/experiment_4"
    os.makedirs(output_dir, exist_ok=True)

    results = run_experiment_4(
        model_name=args.model,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        seed=args.seed,
        workers=args.workers,
        teams_per_condition=args.teams_per_condition,
        n_agents=args.n_agents,
        show_progress=not args.no_progress
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"exp4_ablation_{timestamp}.json")

    analysis = analyze_results(results)
    
    output_data = {
        "experiment": "Experiment 4: Ablation Study (Appendix)",
        "timestamp": timestamp,
        "config": {
            "model": args.model,
            "max_turns": args.max_turns,
            "min_turns_per_phase": args.min_turns_per_phase,
            "teams_per_condition": args.teams_per_condition,
            "n_agents": args.n_agents
        },
        "analysis": analysis,
        "results": results
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
