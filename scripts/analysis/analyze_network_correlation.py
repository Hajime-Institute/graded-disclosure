"""
ネットワーク指標と実験結果の相関分析
"""
import json
import pandas as pd
import numpy as np
import sys

def analyze_correlation(json_file='data/logs/full_experiment_results.json'):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ File not found: {json_file}")
        return

    # データをフラット化
    rows = []
    for entry in data:
        row = {
            "n": entry['n'],
            "diversity": entry['diversity'],
            "topology": entry['topology'],
            "consensus_turns": entry['consensus_turns'],
            "total_strain": entry['total_strain'],
            "consensus_reached": entry['consensus_reached']
        }
        # ネットワーク指標を展開
        if 'network_metrics' in entry and entry['network_metrics']:
            for k, v in entry['network_metrics'].items():
                row[f"net_{k}"] = v
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    print("=" * 80)
    print("📊 Network Correlation Analysis")
    print("=" * 80)
    
    # 基本統計量
    print("\n1. Basic Statistics")
    print(df.describe())
    
    # 相関行列 (数値列のみ)
    print("\n2. Correlation Matrix (Consensus Turns & Strain)")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    
    # ターゲット変数との相関を抽出
    target_cols = ['consensus_turns', 'total_strain']
    network_cols = [c for c in numeric_cols if c.startswith('net_')]
    
    print("\nCorrelation with Targets:")
    print(corr.loc[network_cols, target_cols].sort_values(by='consensus_turns', key=abs, ascending=False))
    
    # トポロジーごとの平均
    print("\n3. Average by Topology")
    print(df.groupby('topology')[target_cols].mean())

if __name__ == "__main__":
    analyze_correlation()

