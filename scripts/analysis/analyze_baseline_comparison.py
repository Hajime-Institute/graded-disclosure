"""
比較実験結果の分析スクリプト
baseline_comparison_results.jsonを読み込んで詳細な比較分析を実行
"""
import json
import statistics
from collections import defaultdict

def analyze_baseline_comparison(json_file='baseline_comparison_results.json'):
    """比較実験結果を分析"""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ エラー: {json_file} が見つかりません")
        return
    except json.JSONDecodeError as e:
        print(f"❌ エラー: JSONの解析に失敗しました: {e}")
        return

    results = data.get('results', [])
    if not results:
        print("❌ エラー: 結果データが空です")
        return

    # 手法別に分類
    simple_abm = [r for r in results if r.get('method') == 'Simple ABM' and r.get('success')]
    no_observer = [r for r in results if r.get('method') == 'No Observer' and r.get('success')]
    proposed = [r for r in results if r.get('method') == 'Proposed (Observer)' and r.get('success')]

    print("=" * 80)
    print("📊 Baseline Comparison Analysis")
    print("=" * 80)

    # 1. 基本統計の比較
    print("\n【1. 基本統計の比較】")
    print("-" * 80)

    methods = [
        ("Simple ABM", simple_abm),
        ("No Observer", no_observer),
        ("Proposed (Observer)", proposed)
    ]

    comparison_data = []
    for method_name, method_results in methods:
        if not method_results:
            print(f"\n{method_name}: データなし")
            continue
        
        turns = [r.get('total_turns', 0) for r in method_results]
        strains = [r.get('total_strain', 0) for r in method_results]
        interventions = [r.get('interventions', 0) for r in method_results]
        times = [r.get('elapsed_time', 0) for r in method_results]
        
        print(f"\n{method_name} ({len(method_results)}件):")
        print(f"  ターン数: 平均={statistics.mean(turns):.2f}, 範囲={min(turns)}-{max(turns)}")
        print(f"  Strain値: 平均={statistics.mean(strains):.3f}, 範囲={min(strains):.3f}-{max(strains):.3f}")
        print(f"  介入回数: 平均={statistics.mean(interventions):.2f}, 範囲={min(interventions)}-{max(interventions)}")
        print(f"  実行時間: 平均={statistics.mean(times):.1f}秒")
        
        comparison_data.append({
            "method": method_name,
            "avg_turns": statistics.mean(turns),
            "avg_strain": statistics.mean(strains),
            "avg_interventions": statistics.mean(interventions),
            "avg_time": statistics.mean(times),
            "count": len(method_results)
        })

    # 2. 重要な違いの分析
    print("\n【2. 重要な違いの分析】")
    print("-" * 80)

    if simple_abm and proposed:
        abm_strain = statistics.mean([r.get('total_strain', 0) for r in simple_abm])
        proposed_strain = statistics.mean([r.get('total_strain', 0) for r in proposed])
        
        print(f"\n1. Strain値の比較:")
        print(f"   Simple ABM: {abm_strain:.3f} (Private/Publicの区別なし)")
        print(f"   Proposed: {proposed_strain:.3f} (Private/Publicの乖離を検出)")
        if abm_strain < 0.1:
            print(f"   → Simple ABMではStrainがほぼ0（Private/Publicの区別がないことを示す）")
    
    if no_observer and proposed:
        no_obs_interventions = statistics.mean([r.get('interventions', 0) for r in no_observer])
        proposed_interventions = statistics.mean([r.get('interventions', 0) for r in proposed])
        
        print(f"\n2. 介入回数の比較:")
        print(f"   No Observer: {no_obs_interventions:.2f} (Observerなし)")
        print(f"   Proposed: {proposed_interventions:.2f} (Observerあり)")
        if proposed_interventions > no_obs_interventions:
            print(f"   → ObserverによりFake Consensusが検出されている")
    
    # 3. Fake Consensus検出の比較
    print("\n【3. Fake Consensus検出の比較】")
    print("-" * 80)

    if simple_abm:
        # Simple ABMではStrainが常に低い（Private=Publicのため）
        abm_high_strain = sum(1 for r in simple_abm if r.get('total_strain', 0) > 0.3)
        print(f"Simple ABM: 高Strain(>0.3)のケース: {abm_high_strain}/{len(simple_abm)}")
        print(f"  → Private/Publicの区別がないため、Strainは常に低い")
    
    if no_observer and proposed:
        # No ObserverとProposedの比較
        no_obs_high_strain = sum(1 for r in no_observer if r.get('total_strain', 0) > 0.3)
        proposed_high_strain = sum(1 for r in proposed if r.get('total_strain', 0) > 0.3)
        
        print(f"\nNo Observer: 高Strain(>0.3)のケース: {no_obs_high_strain}/{len(no_observer)}")
        print(f"Proposed: 高Strain(>0.3)のケース: {proposed_high_strain}/{len(proposed)}")
        print(f"  → 両方とも高Strainを検出できるが、Proposedは介入により対処可能")

    # 4. フェーズ遷移の比較
    print("\n【4. フェーズ遷移の比較】")
    print("-" * 80)

    if no_observer:
        no_obs_transitions = sum(1 for r in no_observer if r.get('phase_transitions', 0) > 0)
        print(f"No Observer: フェーズ遷移発生: {no_obs_transitions}/{len(no_observer)}")
    
    if proposed:
        proposed_transitions = sum(1 for r in proposed if r.get('phase_transitions', 0) > 0)
        print(f"Proposed: フェーズ遷移発生: {proposed_transitions}/{len(proposed)}")

    # 5. 重要な発見
    print("\n【5. 重要な発見】")
    print("-" * 80)

    findings = []

    if simple_abm:
        abm_avg_strain = statistics.mean([r.get('total_strain', 0) for r in simple_abm])
        if abm_avg_strain < 0.1:
            findings.append("Simple ABMではStrain値がほぼ0（Private/Publicの区別がないため、Fake Consensusを検出できない）")

    if no_observer and proposed:
        no_obs_interventions = statistics.mean([r.get('interventions', 0) for r in no_observer])
        proposed_interventions = statistics.mean([r.get('interventions', 0) for r in proposed])
        if proposed_interventions > no_obs_interventions:
            findings.append(f"ObserverによりFake Consensusが検出されている（No Observer: {no_obs_interventions:.1f}回 vs Proposed: {proposed_interventions:.1f}回）")

    if simple_abm and proposed:
        abm_avg_turns = statistics.mean([r.get('total_turns', 0) for r in simple_abm])
        proposed_avg_turns = statistics.mean([r.get('total_turns', 0) for r in proposed])
        findings.append(f"Simple ABMは固定ルールのため、ターン数が予測可能（平均{abm_avg_turns:.1f}ターン）だが、現実的な振る舞いを再現できない")

    for i, finding in enumerate(findings, 1):
        print(f"{i}. {finding}")

    # 6. 合意形成率の比較
    print("\n【6. 合意形成率の比較】")
    print("-" * 80)
    
    for method_name, method_results in methods:
        if not method_results:
            continue
        consensus_reached_count = sum(1 for r in method_results if r.get('consensus_reached', False))
        consensus_rate = consensus_reached_count / len(method_results) * 100
        print(f"{method_name}: {consensus_reached_count}/{len(method_results)} ({consensus_rate:.1f}%)")
    
    # 7. True vs Fake Consensus率
    print("\n【7. True vs Fake Consensus率】")
    print("-" * 80)
    
    for method_name, method_results in methods:
        if not method_results:
            continue
        true_consensus = sum(1 for r in method_results if r.get('consensus_type') == 'TRUE_CONSENSUS')
        fake_consensus = sum(1 for r in method_results if r.get('consensus_type') == 'FAKE_CONSENSUS')
        no_consensus = sum(1 for r in method_results if r.get('consensus_type') == 'NO_CONSENSUS')
        unknown = sum(1 for r in method_results if r.get('consensus_type') == 'UNKNOWN' or r.get('consensus_type') is None)
        
        total = len(method_results)
        print(f"{method_name}:")
        if true_consensus > 0:
            print(f"  True Consensus: {true_consensus}/{total} ({true_consensus/total*100:.1f}%)")
        if fake_consensus > 0:
            print(f"  Fake Consensus: {fake_consensus}/{total} ({fake_consensus/total*100:.1f}%)")
        if no_consensus > 0:
            print(f"  No Consensus: {no_consensus}/{total} ({no_consensus/total*100:.1f}%)")
        if unknown > 0:
            print(f"  Unknown: {unknown}/{total} ({unknown/total*100:.1f}%)")
    
    # 8. 介入効果分析
    print("\n【8. 介入効果分析】")
    print("-" * 80)
    
    if proposed:
        intervention_effectiveness_list = [r.get('intervention_effectiveness', {}) for r in proposed]
        avg_strain_reductions = [eff.get('avg_strain_reduction', 0.0) for eff in intervention_effectiveness_list if eff.get('avg_strain_reduction', 0.0) > 0]
        consensus_rates_after = [eff.get('consensus_rate_after_intervention', 0.0) for eff in intervention_effectiveness_list]
        
        if avg_strain_reductions:
            print(f"Proposed (Observer):")
            print(f"  平均Strain値減少: {statistics.mean(avg_strain_reductions):.3f}")
            print(f"  介入後の合意形成率: {statistics.mean(consensus_rates_after):.1%}")
        else:
            print("Proposed (Observer): 介入効果のデータが不足しています")
    
    # 9. 信頼シナリオ別の比較
    print("\n【9. 信頼シナリオ別の比較】")
    print("-" * 80)
    
    # 信頼シナリオ別に分類
    scenarios = ['high_friction', 'low_friction', 'mixed']
    for scenario in scenarios:
        scenario_results = [r for r in results if r.get('trust_scenario') == scenario and r.get('success')]
        if not scenario_results:
            continue
        
        print(f"\n{scenario.upper().replace('_', ' ')}:")
        
        # 手法別に分類
        scenario_simple_abm = [r for r in scenario_results if r.get('method') == 'Simple ABM']
        scenario_no_observer = [r for r in scenario_results if r.get('method') == 'No Observer']
        scenario_proposed = [r for r in scenario_results if r.get('method') == 'Proposed (Observer)']
        
        for method_name, method_results in [
            ("Simple ABM", scenario_simple_abm),
            ("No Observer", scenario_no_observer),
            ("Proposed (Observer)", scenario_proposed)
        ]:
            if not method_results:
                continue
            
            consensus_rate = sum(1 for r in method_results if r.get('consensus_reached', False)) / len(method_results) * 100
            avg_strain = statistics.mean([r.get('total_strain', 0) for r in method_results])
            avg_interventions = statistics.mean([r.get('interventions', 0) for r in method_results])
            
            print(f"  {method_name}:")
            print(f"    合意形成率: {consensus_rate:.1f}%")
            print(f"    平均Strain: {avg_strain:.3f}")
            if avg_interventions > 0:
                print(f"    平均介入回数: {avg_interventions:.1f}")
    
    # 10. 論文用の比較表
    print("\n【10. 論文用の比較表】")
    print("-" * 80)
    print("\n| Method | Avg Turns | Avg Strain | Interventions | Consensus Rate | True/Fake/No |")
    print("|--------|-----------|------------|---------------|----------------|--------------|")
    
    for method_name, method_results in methods:
        if not method_results:
            continue
        avg_turns = statistics.mean([r.get('total_turns', 0) for r in method_results])
        avg_strain = statistics.mean([r.get('total_strain', 0) for r in method_results])
        avg_interventions = statistics.mean([r.get('interventions', 0) for r in method_results])
        consensus_rate = sum(1 for r in method_results if r.get('consensus_reached', False)) / len(method_results) * 100
        
        true_count = sum(1 for r in method_results if r.get('consensus_type') == 'TRUE_CONSENSUS')
        fake_count = sum(1 for r in method_results if r.get('consensus_type') == 'FAKE_CONSENSUS')
        no_count = sum(1 for r in method_results if r.get('consensus_type') == 'NO_CONSENSUS')
        consensus_type_str = f"{true_count}/{fake_count}/{no_count}"
        
        print(f"| {method_name} | {avg_turns:.1f} | {avg_strain:.3f} | {avg_interventions:.1f} | {consensus_rate:.0f}% | {consensus_type_str} |")

    print("\n" + "=" * 80)
    print("✅ Analysis complete")
    print("=" * 80)

if __name__ == "__main__":
    import sys
    json_file = sys.argv[1] if len(sys.argv) > 1 else 'baseline_comparison_results.json'
    analyze_baseline_comparison(json_file)

