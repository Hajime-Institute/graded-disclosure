"""
社会科学的理論の検証分析スクリプト
既存の実験結果から、アビリーン・パラドックスや腐ったリンゴ効果を定量的に検証する。
"""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_social_theories(json_file='data/logs/full_experiment_results.json'):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ File not found: {json_file}")
        return

    df = pd.DataFrame(data)
    
    print("=" * 80)
    print("🧠 Social Theories Verification Analysis")
    print("=" * 80)

    # 1. The Abilene Paradox (アビリーン・パラドックス)
    # 定義: 合意形成しているにもかかわらず、内部不満（Strain）が高い状態。
    # 検証: Consensus Reached = True のデータにおける、トポロジーごとの平均Strainを比較。
    print("\n① The Abilene Paradox (High Strain despite Consensus)")
    print("-" * 60)
    
    consensus_df = df[df['consensus_reached'] == True]
    
    # Strainの平均値でソート
    abilene_metrics = consensus_df.groupby('topology')['total_strain'].agg(['mean', 'std', 'count']).sort_values(by='mean', ascending=False)
    print(abilene_metrics)
    
    # 特に All Low や User-Low でStrainが高いことを確認
    high_friction_strain = abilene_metrics.loc[['All Low', 'User-Low', 'Mixed']].mean()['mean']
    low_friction_strain = abilene_metrics.loc[['All High']].mean()['mean']
    
    print(f"\n[Result]")
    print(f"High Friction Strain (Avg): {high_friction_strain:.3f}")
    print(f"Low Friction Strain (Avg):  {low_friction_strain:.3f}")
    if high_friction_strain > low_friction_strain * 1.5:
        print("✅ Abilene Paradox Detected: High friction groups reach consensus but with significantly higher internal strain.")
    else:
        print("⚠️ Abilene Paradox Not Clearly Detected.")

    # 2. The "Bad Apple" Effect (腐ったリンゴ効果)
    # 定義: 特定の個人の排除（User-Specific Low）が、全体（All Low）よりもパフォーマンスを下げる。
    # 検証: User-Low vs All Low vs All High の平均ターン数を比較。
    print("\n② The 'Bad Apple' Effect (User-Specific Low Impact)")
    print("-" * 60)
    
    bad_apple_metrics = df.groupby('topology')['consensus_turns'].agg(['mean', 'std', 'count']).sort_values(by='mean', ascending=False)
    print(bad_apple_metrics)
    
    user_low_turns = bad_apple_metrics.loc['User-Low', 'mean']
    all_low_turns = bad_apple_metrics.loc['All Low', 'mean']
    all_high_turns = bad_apple_metrics.loc['All High', 'mean']
    
    print(f"\n[Result]")
    print(f"User-Specific Low (Bad Apple): {user_low_turns:.2f} turns")
    print(f"All Low (Toxic Environment):   {all_low_turns:.2f} turns")
    print(f"All High (Psychological Safety): {all_high_turns:.2f} turns")
    
    if user_low_turns > all_low_turns:
        print("✅ Bad Apple Effect Detected: Excluding one person causes more delay than everyone being hostile.")
    elif user_low_turns > all_high_turns * 2:
        print("✅ Bad Apple Effect Partially Detected: Significant delay compared to safety, though not worse than toxic.")
    else:
        print("⚠️ Bad Apple Effect Not Clearly Detected.")

    # 3. Group Polarization (集団極性化) - 推定
    # データにベクトルがないため、Strainの分散や最大値から推測。
    # 高Strain条件で合意した場合、極端な意見に振れている可能性が高い（妥協せず、どちらかが折れた場合など）。
    # ここでは詳細な検証はスキップし、Strainのばらつきを表示。
    print("\n③ Group Polarization (Strain Variance Indicator)")
    print("-" * 60)
    print("Note: Direct vector analysis requires full logs. Using Strain variance as a proxy for opinion divergence.")
    print(df.groupby('topology')['total_strain'].var().sort_values(ascending=False))

if __name__ == "__main__":
    analyze_social_theories()

