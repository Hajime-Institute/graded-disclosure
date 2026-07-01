"""
テスト結果の詳細分析スクリプト
test_results_parallel.jsonを読み込んで詳細な分析を実行
"""
import json
import statistics
from collections import defaultdict

def analyze_results(json_file='test_results_parallel.json'):
    """結果ファイルを読み込んで分析を実行"""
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

    basic_tests = [r for r in results if "Basic" in r.get('test_name', '')]
    friction_tests = [r for r in results if "High Friction" in r.get('test_name', '')]

    print("=" * 80)
    print("📊 詳細分析レポート: System Cognitive Science Simulation Results")
    print("=" * 80)

    # 1. 基本統計
    print("\n【1. 基本統計】")
    print("-" * 80)

    all_turns = [r.get('total_turns', 0) for r in results]
    all_interventions = [r.get('interventions', 0) for r in results]
    all_times = [r.get('elapsed_time', 0) for r in results]

    print(f"ターン数:")
    print(f"  平均: {statistics.mean(all_turns):.2f}")
    print(f"  中央値: {statistics.median(all_turns):.2f}")
    if len(all_turns) > 1:
        print(f"  標準偏差: {statistics.stdev(all_turns):.2f}")
    print(f"  範囲: {min(all_turns)} - {max(all_turns)}")

    print(f"\n介入回数:")
    print(f"  平均: {statistics.mean(all_interventions):.2f}")
    print(f"  中央値: {statistics.median(all_interventions):.2f}")
    if len(all_interventions) > 1:
        print(f"  標準偏差: {statistics.stdev(all_interventions):.2f}")
    print(f"  範囲: {min(all_interventions)} - {max(all_interventions)}")

    print(f"\n実行時間:")
    print(f"  平均: {statistics.mean(all_times):.1f}秒")
    print(f"  中央値: {statistics.median(all_times):.1f}秒")
    if len(all_times) > 1:
        print(f"  標準偏差: {statistics.stdev(all_times):.1f}秒")
    print(f"  範囲: {min(all_times):.1f} - {max(all_times):.1f}秒")

    # 2. テストタイプ別の比較
    print("\n【2. テストタイプ別の比較】")
    print("-" * 80)

    if basic_tests:
        basic_turns = [r.get('total_turns', 0) for r in basic_tests]
        basic_interventions = [r.get('interventions', 0) for r in basic_tests]
        basic_times = [r.get('elapsed_time', 0) for r in basic_tests]
        
        print(f"基本テスト ({len(basic_tests)}件):")
        print(f"  平均ターン数: {statistics.mean(basic_turns):.2f}")
        print(f"  平均介入回数: {statistics.mean(basic_interventions):.2f}")
        print(f"  平均実行時間: {statistics.mean(basic_times):.1f}秒")
        print(f"  フェーズ遷移: {sum(1 for r in basic_tests if r.get('phase_transitions', 0) > 0)}/{len(basic_tests)}件で発生")
        final_phases = set(r.get('final_phase', '') for r in basic_tests)
        print(f"  最終フェーズ: {', '.join(final_phases) if final_phases else 'N/A'}")

    if friction_tests:
        friction_turns = [r.get('total_turns', 0) for r in friction_tests]
        friction_interventions = [r.get('interventions', 0) for r in friction_tests]
        friction_times = [r.get('elapsed_time', 0) for r in friction_tests]
        
        print(f"\n高摩擦テスト ({len(friction_tests)}件):")
        print(f"  平均ターン数: {statistics.mean(friction_turns):.2f}")
        print(f"  平均介入回数: {statistics.mean(friction_interventions):.2f}")
        print(f"  平均実行時間: {statistics.mean(friction_times):.1f}秒")
        print(f"  フェーズ遷移: {sum(1 for r in friction_tests if r.get('phase_transitions', 0) > 0)}/{len(friction_tests)}件で発生")
        final_phases = set(r.get('final_phase', '') for r in friction_tests)
        print(f"  最終フェーズ: {', '.join(final_phases) if final_phases else 'N/A'}")

    # 比較
    if basic_tests and friction_tests:
        print(f"\n📈 差異分析:")
        turn_diff = statistics.mean(friction_turns) - statistics.mean(basic_turns)
        intervention_diff = statistics.mean(friction_interventions) - statistics.mean(basic_interventions)
        time_diff = statistics.mean(friction_times) - statistics.mean(basic_times)
        
        basic_avg_turns = statistics.mean(basic_turns)
        basic_avg_interventions = statistics.mean(basic_interventions)
        basic_avg_times = statistics.mean(basic_times)
        
        print(f"  ターン数: 高摩擦は基本より {turn_diff:.1f}ターン多い ({turn_diff/basic_avg_turns*100:.1f}%増)")
        if basic_avg_interventions > 0:
            print(f"  介入回数: 高摩擦は基本より {intervention_diff:.1f}回多い ({intervention_diff/basic_avg_interventions*100:.1f}%増)")
        else:
            print(f"  介入回数: 高摩擦は基本より {intervention_diff:.1f}回多い")
        print(f"  実行時間: 高摩擦は基本より {time_diff:.1f}秒長い ({time_diff/basic_avg_times*100:.1f}%増)")

    # 3. フェーズ遷移の分析
    print("\n【3. フェーズ遷移の分析】")
    print("-" * 80)

    phase_transitions = []
    for r in results:
        for trans in r.get('phase_history', []):
            phase_transitions.append(trans)

    if phase_transitions:
        print(f"総フェーズ遷移数: {len(phase_transitions)}")
        transitions_by_type = defaultdict(int)
        for trans in phase_transitions:
            key = f"{trans.get('from_phase', '?')} → {trans.get('to_phase', '?')}"
            transitions_by_type[key] += 1
        
        print("\n遷移パターン:")
        for pattern, count in sorted(transitions_by_type.items(), key=lambda x: -x[1]):
            print(f"  {pattern}: {count}回")
        
        transition_turns = [trans.get('turn', 0) for trans in phase_transitions if trans.get('turn', 0) is not None]
        if transition_turns:
            print(f"\n平均遷移ターン: {statistics.mean(transition_turns):.1f}ターン目")
    else:
        print("フェーズ遷移は発生しませんでした")

    # 4. 介入パターンの分析
    print("\n【4. 介入パターンの分析】")
    print("-" * 80)

    all_interventions = []
    for r in results:
        for interv in r.get('intervention_history', []):
            all_interventions.append(interv)

    if all_interventions:
        print(f"総介入回数: {len(all_interventions)}")
        
        # ターゲットエージェント別
        target_counts = defaultdict(int)
        for interv in all_interventions:
            target_counts[interv.get('target_agent', 'Unknown')] += 1
        
        print("\nターゲットエージェント別:")
        for agent, count in sorted(target_counts.items(), key=lambda x: -x[1]):
            print(f"  {agent}: {count}回 ({count/len(all_interventions)*100:.1f}%)")
        
        # ターン別の介入分布
        turn_interventions = defaultdict(int)
        for interv in all_interventions:
            turn_interventions[interv.get('turn', -1)] += 1
        
        print("\nターン別介入分布:")
        for turn in sorted(turn_interventions.keys()):
            print(f"  ターン {turn}: {turn_interventions[turn]}回")
        
        # Strain値の分析
        strains = []
        for interv in all_interventions:
            strain = interv.get('violation', {}).get('strain', 0)
            if strain > 0:
                strains.append(strain)
        
        if strains:
            print(f"\nStrain値の統計:")
            print(f"  平均: {statistics.mean(strains):.3f}")
            print(f"  中央値: {statistics.median(strains):.3f}")
            print(f"  範囲: {min(strains):.3f} - {max(strains):.3f}")
            threshold = 0.4
            over_threshold = sum(1 for s in strains if s >= threshold)
            print(f"  閾値({threshold})超過: {over_threshold}/{len(strains)} ({over_threshold/len(strains)*100:.1f}%)")
    else:
        print("介入は発生しませんでした")

    # 5. 相関分析
    print("\n【5. 相関分析】")
    print("-" * 80)

    # ターン数と介入回数の相関
    if len(results) > 1:
        turns_list = [r.get('total_turns', 0) for r in results]
        interventions_list = [r.get('interventions', 0) for r in results]
        
        # ピアソン相関係数の計算
        mean_turns = statistics.mean(turns_list)
        mean_interventions = statistics.mean(interventions_list)
        
        numerator = sum((turns_list[i] - mean_turns) * (interventions_list[i] - mean_interventions) 
                        for i in range(len(turns_list)))
        denominator_turns = sum((t - mean_turns)**2 for t in turns_list)
        denominator_interventions = sum((i - mean_interventions)**2 for i in interventions_list)
        
        if denominator_turns > 0 and denominator_interventions > 0:
            correlation = numerator / (denominator_turns * denominator_interventions)**0.5
            print(f"ターン数と介入回数の相関係数: {correlation:.3f}")
            if abs(correlation) > 0.7:
                print("  → 強い相関あり")
            elif abs(correlation) > 0.4:
                print("  → 中程度の相関あり")
            else:
                print("  → 弱い相関")
        else:
            print("相関係数を計算できませんでした（分散が0）")

    # 6. 重要な発見
    print("\n【6. 重要な発見】")
    print("-" * 80)

    findings = []

    # 発見1: 高摩擦環境での介入増加
    if basic_tests and friction_tests:
        basic_avg = statistics.mean([r.get('interventions', 0) for r in basic_tests])
        friction_avg = statistics.mean([r.get('interventions', 0) for r in friction_tests])
        if friction_avg > basic_avg * 1.5:
            findings.append(f"高摩擦環境では介入回数が{basic_avg:.1f}回から{friction_avg:.1f}回に増加（{friction_avg/basic_avg:.1f}倍）")

    # 発見2: フェーズ遷移の有無
    basic_with_transition = sum(1 for r in basic_tests if r.get('phase_transitions', 0) > 0)
    friction_with_transition = sum(1 for r in friction_tests if r.get('phase_transitions', 0) > 0)
    if basic_with_transition > friction_with_transition:
        findings.append(f"基本テストでは{basic_with_transition}/{len(basic_tests)}件でフェーズ遷移が発生したが、高摩擦テストでは{friction_with_transition}/{len(friction_tests)}件のみ（フェーズ遷移が抑制される傾向）")

    # 発見3: ターン数の増加
    if basic_tests and friction_tests:
        basic_avg_turns = statistics.mean([r.get('total_turns', 0) for r in basic_tests])
        friction_avg_turns = statistics.mean([r.get('total_turns', 0) for r in friction_tests])
        if friction_avg_turns > basic_avg_turns * 1.5:
            findings.append(f"高摩擦環境ではターン数が{basic_avg_turns:.1f}から{friction_avg_turns:.1f}に増加（約{friction_avg_turns/basic_avg_turns:.1f}倍）")

    # 発見4: 特定エージェントへの集中
    if all_interventions:
        target_counts = defaultdict(int)
        for interv in all_interventions:
            target_counts[interv.get('target_agent', 'Unknown')] += 1
        if target_counts:
            max_target = max(target_counts.items(), key=lambda x: x[1])
            if max_target[1] / len(all_interventions) > 0.5:
                findings.append(f"介入の{max_target[1]/len(all_interventions)*100:.1f}%が{max_target[0]}に集中（組織的摩擦の非対称性を示唆）")

    # 発見5: 20ターンに達したケース
    max_turn_reached = sum(1 for r in results if r.get('total_turns', 0) >= 20)
    if max_turn_reached > 0:
        findings.append(f"{max_turn_reached}件のテストが20ターン（最大値）に達した")

    if findings:
        for i, finding in enumerate(findings, 1):
            print(f"{i}. {finding}")
    else:
        print("特筆すべき発見はありませんでした")

    print("\n" + "=" * 80)
    print("✅ 分析完了")
    print("=" * 80)

if __name__ == "__main__":
    import sys
    json_file = sys.argv[1] if len(sys.argv) > 1 else 'test_results_parallel.json'
    analyze_results(json_file)

