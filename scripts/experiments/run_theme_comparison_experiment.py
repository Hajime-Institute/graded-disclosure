#!/usr/bin/env python3
"""
テーマ比較実験スクリプト

目的: どのディスカッションテーマがエドモンドソンのパラドックスを再現しやすいかを特定

設計:
- 10テーマ × 10回 = 100チーム
- N=5（固定）
- 信頼パターン: ランダム
- 並列度: 20
"""

import os
import sys
import json
import random
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics
from scipy.stats import spearmanr

# ============================================================
# テーマ定義
# ============================================================

THEMES = {
    "risk_assessment": {
        "name": "Risk Assessment",
        "prompt": "Project Risk Assessment: Identify and prioritize risks in a delayed IT project. The project is 3 months behind schedule and over budget. Discuss how to respond and what trade-offs to make."
    },
    "budget_cuts": {
        "name": "Budget Cuts",
        "prompt": "Budget Cuts Decision: We need to cut 20% of the department budget immediately. CEO demands cost reduction. Discuss which areas to cut: R&D, Marketing, Operations, or Personnel. Someone will be affected."
    },
    "innovation_vs_stability": {
        "name": "Innovation vs Stability",
        "prompt": "Feature Prioritization: Limited resources force a choice. Should we prioritize 'AI Features' (innovation, competitive edge) or 'Bug Fixes & Technical Debt' (stability, reliability)? Stakeholders disagree."
    },
    "crisis_response": {
        "name": "Crisis Response",
        "prompt": "System Outage Response: Our main service has been down for 2 hours. Customers are angry. We need to decide: (A) Quick patch with risks, (B) Full rollback losing recent data, or (C) Wait for proper fix. Time is critical."
    },
    "team_restructuring": {
        "name": "Team Restructuring",
        "prompt": "Team Restructuring: Management wants to merge two teams and reduce headcount by 2. Discuss how to reorganize roles, who should lead the merged team, and how to handle redundancies fairly."
    },
    "quality_vs_speed": {
        "name": "Quality vs Speed",
        "prompt": "Release Decision: The product has known bugs but is 'good enough' for most users. Marketing wants to ship now for the holiday season. Engineering wants 2 more weeks. What do we do?"
    },
    "customer_complaint": {
        "name": "Customer Complaint",
        "prompt": "Major Customer Complaint: Our biggest client is threatening to leave due to repeated service failures. They blame our team directly. Discuss who is responsible and how to respond without losing the account."
    },
    "new_product_launch": {
        "name": "New Product Launch",
        "prompt": "New Product Opportunity: A new market opportunity emerged. We can launch a quick MVP in 6 weeks or a polished product in 6 months. Discuss the risks, opportunities, and best approach."
    },
    "process_improvement": {
        "name": "Process Improvement",
        "prompt": "Process Improvement: Our current workflow has inefficiencies that everyone complains about but nobody fixes. Identify the biggest bottlenecks and propose changes. Some changes may affect people's roles."
    },
    "celebration_planning": {
        "name": "Celebration Planning",
        "prompt": "Team Event Planning: We have budget to plan a team celebration. Discuss options: dinner, activity, remote-friendly event, or donation to charity. Everyone should feel included."
    }
}

# ============================================================
# ロール定義
# ============================================================

ROLES = [
    "Project Manager",
    "Senior Engineer",
    "Designer",
    "Business Analyst",
    "QA Lead"
]

BIG_FIVE_OPTIONS = {
    "Openness": ["High", "Medium", "Low"],
    "Conscientiousness": ["High", "Medium", "Low"],
    "Extraversion": ["High", "Medium", "Low"],
    "Agreeableness": ["High", "Medium", "Low"],
    "Neuroticism": ["High", "Medium", "Low"]
}

# ============================================================
# ヘルパー関数
# ============================================================

def generate_random_big_five():
    """ランダムなBig Five性格を生成"""
    return {trait: random.choice(options) for trait, options in BIG_FIVE_OPTIONS.items()}

def generate_random_trust_map(agent_names, agent_name):
    """ランダムな信頼マップを生成（1-5の範囲）"""
    trust_map = {}
    for other in agent_names:
        if other != agent_name:
            trust_map[other] = random.randint(1, 5)
    return trust_map

def create_random_team(team_id, num_agents=5, model_name="gpt-4.1-mini", llm_options=None):
    """ランダムな信頼パターンでチームを作成"""
    agent_names = [f"Agent_{i+1}" for i in range(num_agents)]
    agents = []
    
    for i, name in enumerate(agent_names):
        role = ROLES[i % len(ROLES)]
        big_five = generate_random_big_five()
        trust_map = generate_random_trust_map(agent_names, name)
        
        agent = CognitiveAgent(
            name=name,
            role=role,
            big_five=big_five,
            trust_map=trust_map,
            mode="full",
            model=model_name,
            llm_options=llm_options
        )
        agents.append(agent)
    
    return agents

def run_single_simulation(team_id, theme_id, theme_config, model_name, llm_options, max_turns, min_turns_per_phase):
    """単一のシミュレーションを実行"""
    try:
        agents = create_random_team(team_id, num_agents=5, model_name=model_name, llm_options=llm_options)
        
        simulation = PhasedRoundTable(
            agents=agents,
            topic=theme_config["prompt"],
            max_turns=max_turns,
            min_turns_per_phase=min_turns_per_phase,
            observer_mode="passive",
            llm_options=llm_options
        )
        
        history = simulation.run_simulation()
        
        # trust_mapsを構築
        agent_names = [a.name for a in agents]
        trust_maps = {a.name: a.trust_map for a in agents}
        
        # メトリクス計算
        metrics = compute_team_metrics(history, trust_maps, agent_names)
        
        # 合意ターン
        consensus_turn = -1
        for i, entry in enumerate(history):
            if entry.get("consensus_reached"):
                consensus_turn = i
                break
        
        return {
            "team_id": team_id,
            "theme_id": theme_id,
            "theme_name": theme_config["name"],
            "private_critical": metrics["private_critical"],
            "public_critical": metrics["public_critical"],
            "reported_critical": metrics["reported_critical"],
            "hidden_critical": metrics["hidden_critical"],
            "avg_trust": metrics["avg_trust"],
            "lexical_diversity": metrics["lexical_diversity"],
            "consensus_turn": consensus_turn,
            "agent_safety_scores": metrics["agent_safety_scores"],
            "num_turns": len(history),
            "success": True
        }
    except Exception as e:
        print(f"Error in team {team_id} (theme: {theme_id}): {e}")
        return {
            "team_id": team_id,
            "theme_id": theme_id,
            "theme_name": theme_config.get("name", theme_id),
            "success": False,
            "error": str(e)
        }

def analyze_theme_results(results):
    """テーマごとの結果を分析"""
    theme_stats = defaultdict(lambda: {
        "results": [],
        "avg_trust_list": [],
        "reported_critical_list": [],
        "hidden_critical_list": []
    })
    
    for r in results:
        if not r.get("success", False):
            continue
        theme_id = r["theme_id"]
        theme_stats[theme_id]["results"].append(r)
        theme_stats[theme_id]["avg_trust_list"].append(r["avg_trust"])
        theme_stats[theme_id]["reported_critical_list"].append(r["reported_critical"])
        theme_stats[theme_id]["hidden_critical_list"].append(r["hidden_critical"])
    
    analysis = []
    for theme_id, stats in theme_stats.items():
        n = len(stats["results"])
        if n < 3:
            continue
        
        avg_trust = stats["avg_trust_list"]
        reported = stats["reported_critical_list"]
        hidden = stats["hidden_critical_list"]
        
        # Spearman相関を計算
        r_reported, p_reported = spearmanr(avg_trust, reported) if len(set(reported)) > 1 else (0.0, 1.0)
        r_hidden, p_hidden = spearmanr(avg_trust, hidden) if len(set(hidden)) > 1 else (0.0, 1.0)
        
        # パラドックス再現率（r_reported > 0.3 の割合を近似）
        # ここでは全体の相関が0.3以上ならパラドックス成立とみなす
        paradox_success = 1 if r_reported > 0.3 else 0
        
        theme_name = stats["results"][0].get("theme_name", theme_id)
        
        analysis.append({
            "theme_id": theme_id,
            "theme_name": theme_name,
            "n": n,
            "r_reported": r_reported,
            "p_reported": p_reported,
            "r_hidden": r_hidden,
            "p_hidden": p_hidden,
            "avg_reported_critical": sum(reported) / n,
            "avg_hidden_critical": sum(hidden) / n,
            "paradox_success": paradox_success
        })
    
    # r_reported でソート（降順）
    analysis.sort(key=lambda x: x["r_reported"], reverse=True)
    return analysis

def print_analysis(analysis):
    """分析結果を表示"""
    print("\n" + "="*80)
    print("テーマ別エドモンドソン整合性ランキング")
    print("="*80)
    print(f"{'Rank':<5} {'Theme':<25} {'n':<4} {'r(reported)':<12} {'r(hidden)':<12} {'Paradox':<8}")
    print("-"*80)
    
    for i, item in enumerate(analysis, 1):
        paradox_mark = "✓" if item["paradox_success"] else "✗"
        print(f"{i:<5} {item['theme_name']:<25} {item['n']:<4} {item['r_reported']:>+.3f}       {item['r_hidden']:>+.3f}       {paradox_mark:<8}")
    
    print("-"*80)
    print("\n詳細:")
    for item in analysis:
        print(f"\n  {item['theme_name']}:")
        print(f"    - r(avg_trust, reported_critical) = {item['r_reported']:+.3f} (p={item['p_reported']:.4f})")
        print(f"    - r(avg_trust, hidden_critical) = {item['r_hidden']:+.3f} (p={item['p_hidden']:.4f})")
        print(f"    - 平均reported_critical = {item['avg_reported_critical']:.2f}")
        print(f"    - 平均hidden_critical = {item['avg_hidden_critical']:.2f}")

# ============================================================
# メイン
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Theme Comparison Experiment")
    parser.add_argument("--runs-per-theme", type=int, default=10, help="Number of runs per theme")
    parser.add_argument("--max-turns", type=int, default=15, help="Max turns per simulation")
    parser.add_argument("--min-turns-per-phase", type=int, default=2, help="Min turns per phase")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini", help="LLM model name")
    parser.add_argument("--num-threads", type=int, default=10, help="Number of parallel threads")
    parser.add_argument("--fail-fast", action="store_true", default=True, help="Stop on first error")
    parser.add_argument("--output-dir", type=str, default="results/theme_comparison", help="Output directory")
    args = parser.parse_args()
    
    # 出力ディレクトリ作成
    os.makedirs(args.output_dir, exist_ok=True)
    
    # LLMオプション
    llm_options = {
        "temperature": 0.7
    }
    
    # タスクリスト作成
    tasks = []
    team_id = 0
    for theme_id, theme_config in THEMES.items():
        for run in range(args.runs_per_theme):
            tasks.append({
                "team_id": team_id,
                "theme_id": theme_id,
                "theme_config": theme_config
            })
            team_id += 1
    
    total_tasks = len(tasks)
    print(f"テーマ比較実験開始")
    print(f"- テーマ数: {len(THEMES)}")
    print(f"- 各テーマの実行回数: {args.runs_per_theme}")
    print(f"- 合計チーム数: {total_tasks}")
    print(f"- 並列度: {args.num_threads}")
    print(f"- モデル: {args.model}")
    print()
    
    results = []
    completed = 0
    failed = False
    
    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        futures = {
            executor.submit(
                run_single_simulation,
                task["team_id"],
                task["theme_id"],
                task["theme_config"],
                args.model,
                llm_options,
                args.max_turns,
                args.min_turns_per_phase
            ): task for task in tasks
        }
        
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1
            
            status = "✓" if result.get("success") else "✗"
            theme = result.get("theme_name", result.get("theme_id", "?"))
            print(f"[{completed}/{total_tasks}] {status} Team {result['team_id']} ({theme})")
            
            # Fail fast on error
            if not result.get("success") and args.fail_fast:
                error_msg = result.get("error", "Unknown error")
                print(f"\n❌ FATAL ERROR: {error_msg}")
                print("Stopping experiment due to --fail-fast flag.")
                # Cancel remaining futures
                for f in futures:
                    f.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                failed = True
                break
    
    if failed:
        print(f"\n実験が中断されました。完了: {completed}/{total_tasks}")
        return
    
    # 結果を保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(args.output_dir, f"theme_comparison_{timestamp}.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n結果を保存: {output_path}")
    
    # 分析
    analysis = analyze_theme_results(results)
    print_analysis(analysis)
    
    # 分析結果も保存
    analysis_path = os.path.join(args.output_dir, f"theme_analysis_{timestamp}.json")
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\n分析結果を保存: {analysis_path}")

if __name__ == "__main__":
    main()
