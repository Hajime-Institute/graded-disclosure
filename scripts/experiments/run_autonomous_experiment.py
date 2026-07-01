"""
自律的収束モデルの検証実験スクリプト
Observerによる介入なしで、エージェントが自律的に合意形成に至るプロセスを検証する。
"""
import json
import os
import time
from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.observer import Observer

def run_autonomous_experiment():
    print("=" * 80)
    print("🔬 Autonomous Convergence Experiment")
    print("=" * 80)
    
    # シナリオ設定: 高摩擦だが解決可能なシナリオ
    scenario_config = {
        "topic": "Feature Prioritization. We have limited resources. Should we prioritize 'AI Features' (innovation) or 'Bug Fixes' (stability)?",
        "agents": [
            {
                "name": "Agent_A",
                "role": "Product Manager",
                "big_five": {"Openness": "High", "Conscientiousness": "Low", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_B": 3, "Agent_C": 4}
            },
            {
                "name": "Agent_B",
                "role": "Tech Lead",
                "big_five": {"Openness": "Low", "Conscientiousness": "High", "Extraversion": "Low", "Agreeableness": "Low", "Neuroticism": "High"},
                "trust_map": {"Agent_A": 2, "Agent_C": 3} # Agent_A (PM) と対立しやすい
            },
            {
                "name": "Agent_C",
                "role": "Designer",
                "big_five": {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "Moderate", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_A": 4, "Agent_B": 4} # 調停役
            }
        ]
    }
    
    # 比較条件: 
    # 1. Standard: 通常の自律モデル
    # 2. High Pressure: ターン数が短い（時間的プレッシャーが高い）
    conditions = [
        {"name": "Standard Autonomy", "max_turns": 15},
        {"name": "High Time Pressure", "max_turns": 8}
    ]
    
    results = []
    
    for condition in conditions:
        print(f"\n🚀 Running Condition: {condition['name']} (Max Turns: {condition['max_turns']})")
        
        # エージェントのセットアップ
        agents = []
        for cfg in scenario_config['agents']:
            agents.append(CognitiveAgent(
                name=cfg['name'],
                role=cfg['role'],
                big_five=cfg['big_five'],
                trust_map=cfg['trust_map']
            ))
            
        # シミュレーションのセットアップ
        # Observerは有効にするが、介入閾値を非常に高くして介入を防ぐ（Strainの記録のみ目的）
        rt = PhasedRoundTable(
            scenario_config['topic'],
            agents,
            task_type="decision_making",
            min_turns_per_phase=2,
            enable_observer=True,
            intervention_threshold=1.0 # 介入しない
        )
        rt.max_turns = condition['max_turns']
        
        # 実行
        history = rt.run_simulation()
        
        # 分析
        observer = Observer()
        analyzed_history, total_strain = observer.analyze_history(history)
        
        # 合意形成の確認
        consensus_reached = rt.consensus_reached
        consensus_turn = rt.consensus_turn
        
        # 結果の保存
        result = {
            "condition": condition['name'],
            "consensus_reached": consensus_reached,
            "consensus_turn": consensus_turn,
            "total_strain": total_strain,
            "final_phase": rt.current_phase,
            "history": analyzed_history
        }
        
        results.append(result)
        
        print(f"✅ Completed. Consensus: {consensus_reached}, Turn: {consensus_turn}, Strain: {total_strain:.3f}")

    # JSON保存
    os.makedirs("data/autonomous_study", exist_ok=True)
    with open("data/autonomous_study/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to data/autonomous_study/results.json")
    
    # 簡易レポート
    print("\n" + "=" * 80)
    print("📊 Autonomous Experiment Report")
    print("=" * 80)
    for r in results:
        print(f"Condition: {r['condition']}")
        print(f"  Consensus: {'YES' if r['consensus_reached'] else 'NO'} (Turn {r['consensus_turn']})")
        print(f"  Total Strain: {r['total_strain']:.3f}")
        print("-" * 40)

if __name__ == "__main__":
    run_autonomous_experiment()

