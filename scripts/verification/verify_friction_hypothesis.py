"""
摩擦係数仮説の検証スクリプト
Strain（組織的摩擦）が実際に合意形成コスト（ターン数）と相関しているか、
つまり「摩擦」として物理的に機能しているかを確認する。
"""
import json
import pandas as pd
import numpy as np
from scipy import stats

def verify_friction():
    json_file = 'data/logs/full_experiment_results.json'
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ File not found: {json_file}")
        return

    df = pd.DataFrame(data)
    
    # 合意に至ったデータのみを使用（合意していないとターン数が打ち切りで不正確なため）
    # ただし、合意しなかった＝摩擦が無限大、という解釈も可能だが、今回は有限値で見る
    consensus_df = df[df['consensus_reached'] == True]
    
    if len(consensus_df) < 5:
        print("Not enough data points for correlation analysis.")
        return

    strain = consensus_df['total_strain']
    turns = consensus_df['consensus_turns']
    
    print("=" * 80)
    print("🧪 Friction Hypothesis Verification")
    print("=" * 80)
    
    # 1. Pearson Correlation (線形相関)
    pearson_r, p_value = stats.pearsonr(strain, turns)
    print(f"Pearson Correlation (r): {pearson_r:.3f} (p={p_value:.3e})")
    
    # 2. Spearman Correlation (順位相関 - 非線形も含む)
    spearman_r, _ = stats.spearmanr(strain, turns)
    print(f"Spearman Correlation (rho): {spearman_r:.3f}")
    
    # 3. 回帰分析 (Linear vs Exponential)
    # Linear: T = a * Strain + b
    slope, intercept, _, _, _ = stats.linregress(strain, turns)
    r_squared_linear = pearson_r ** 2
    
    # Exponential: T = a * exp(b * Strain) -> log(T) = log(a) + b * Strain
    # log(T) と Strain の線形回帰
    log_turns = np.log(turns)
    slope_exp, intercept_exp, r_val_exp, _, _ = stats.linregress(strain, log_turns)
    r_squared_exp = r_val_exp ** 2
    
    print(f"\nModel Fit ($R^2$):")
    print(f"  Linear Model (T ~ µ):      {r_squared_linear:.3f}")
    print(f"  Exponential Model (T ~ e^µ): {r_squared_exp:.3f}")
    
    print("\n[Conclusion]")
    if pearson_r > 0.5:
        print("✅ Strong positive correlation confirmed. Strain acts as Friction.")
        if r_squared_exp > r_squared_linear:
            print("📈 Exponential model fits better! (Non-linear dynamics confirmed)")
        else:
            print("📏 Linear model fits better.")
    else:
        print("⚠️ Correlation is weak. Hypothesis may need refinement.")

if __name__ == "__main__":
    verify_friction()

