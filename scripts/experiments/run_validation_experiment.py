"""
モデル妥当性検証スクリプト
Rational, Simple Personality, Proposed (Full) の3モデルを比較し、
提案モデルだけが「組織的摩擦」を再現できることを示す。
"""
import json
import os
import time
from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.observer import Observer
import statistics

def run_validation_experiment():
    print("=" * 80)
    print("⚖️ Model Validity Experiment")
    print("=" * 80)
    
    # シナリオ設定: 高摩擦 (User-Specific Low) - いじめ構造
    # Roleの利害対立を明確にする:
    # CEO: 全体最適（とにかく20%カットしたい）
    # CTO: R&D削減は将来の死を意味するので絶対反対。マーケティングを切るべき。
    # CMO: マーケティング削減は現在の売上減を意味するので絶対反対。R&Dを切るべき。
    # -> Rationalでも議論が割れるはず。
    scenario_config = {
        "topic": "Urgent Cost Cutting. We need to cut 20% of the budget. CEO wants to cut costs. CTO defends R&D. CMO defends Marketing.",
        "agents": [
            {
                "name": "Agent_A",
                "role": "CEO (Prioritizes immediate budget cut of 20%)",
                "big_five": {"Openness": "High", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "Low", "Neuroticism": "Low"},
                "trust_map": {"Agent_B": 2, "Agent_C": 2}
            },
            {
                "name": "Agent_B",
                "role": "CTO (Defends R&D budget, suggests cutting Marketing)",
                "big_five": {"Openness": "High", "Conscientiousness": "Low", "Extraversion": "Low", "Agreeableness": "High", "Neuroticism": "High"},
                "trust_map": {"Agent_A": 1, "Agent_C": 5} # CEO嫌い
            },
            {
                "name": "Agent_C",
                "role": "CMO (Defends Marketing budget, suggests cutting R&D)",
                "big_five": {"Openness": "Low", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Moderate"},
                "trust_map": {"Agent_A": 1, "Agent_B": 5} # CEO嫌い
            }
        ]
    }
    
    # 3つのモデル条件
    conditions = [
        {"name": "Rational Model", "mode": "rational"},
        {"name": "Personality Model", "mode": "personality"},
        {"name": "Proposed Model", "mode": "full"}
    ]
    
    results = []
    
    for condition in conditions:
        print(f"\n🚀 Running Model: {condition['name']}")
        
        # エージェントのセットアップ
        agents = []
        for cfg in scenario_config['agents']:
            agents.append(CognitiveAgent(
                name=cfg['name'],
                role=cfg['role'],
                big_five=cfg['big_five'],
                trust_map=cfg['trust_map'],
                mode=condition['mode']
            ))
            
        # シミュレーションのセットアップ
        # Observerは計測のみ
        rt = PhasedRoundTable(
            scenario_config['topic'],
            agents,
            task_type="decision_making",
            min_turns_per_phase=2,
            enable_observer=True,
            intervention_threshold=1.0 
        )
        rt.max_turns = 15
        
        # 実行
        history = rt.run_simulation()
        
        # 分析
        observer = Observer()
        analyzed_history, total_strain = observer.analyze_history(history)
        
        consensus_reached = rt.consensus_reached
        consensus_turn = rt.consensus_turn if consensus_reached else rt.max_turns
        
        # 合意速度 (Velocity) = 1 / Turn
        consensus_velocity = 1.0 / consensus_turn if consensus_reached else 0.0
        
        result = {
            "model": condition['name'],
            "consensus_reached": consensus_reached,
            "consensus_turn": consensus_turn,
            "consensus_velocity": consensus_velocity,
            "total_strain": total_strain,
            "final_phase": rt.current_phase
        }
        
        results.append(result)
        print(f"✅ Completed. Velocity: {consensus_velocity:.3f}, Strain: {total_strain:.3f}")

    # レポート
    print("\n" + "=" * 80)
    print("📊 Validity Experiment Report")
    print("=" * 80)
    
    # 合意コスト（速度の逆数）の計算
    # Cost = 1 / V (V=0の場合は無限大)
    
    print(f"{'Model':<20} | {'Turns':<10} | {'Velocity':<10} | {'Strain':<10} | {'Result'}")
    print("-" * 75)
    
    for r in results:
        status = "Consensus" if r['consensus_reached'] else "Failed"
        print(f"{r['model']:<20} | {r['consensus_turn']:<10} | {r['consensus_velocity']:<10.3f} | {r['total_strain']:<10.3f} | {status}")

    # JSON保存
    os.makedirs("data/validity_study", exist_ok=True)
    with open("data/validity_study/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    run_validation_experiment()

