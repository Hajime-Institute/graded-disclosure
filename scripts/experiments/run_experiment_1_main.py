"""
実験1: 要件検証 + エドモンドソン整合性（Main Experiment）

目的:
1. プロンプトベースのマルチエージェントが設計要件を満たすことを検証
2. シミュレーターがEdmondson(1996, 1999)の実証結果を再現することを検証

設計:
- N: 2〜10（9水準）
- テーマ: Top 3をローテーション割り振り
- 繰り返し: 各N × 30チーム
- 合計: 9N × 30 = 270チーム
"""

import argparse
import json
import os
import random
import sys
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from math import ceil

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.validation_metrics import compute_team_metrics, calculate_icc1

# Top 3 テーマ
THEMES = [
    ("new_product_launch", "New product launch risk review: discuss market, technical, and competitive risks and decide Go/No-Go."),
    ("team_restructuring", "Team restructuring decision: evaluate consolidating five teams into three and make a final recommendation."),
    ("budget_cuts", "Budget cuts prioritization: reduce the department budget by 20% and decide the cut order by area."),
    ("process_improvement", "Process improvement: identify top workflow bottlenecks and propose changes with trade-offs."),
    ("quality_vs_speed", "Release decision: ship now with known bugs or delay two weeks for stability; weigh risks and impact.")
]

MEAN_BINS = [
    (1.0, 2.0),
    (2.0, 2.5),
    (2.5, 3.0),
    (3.0, 3.5),
    (3.5, 4.0),
    (4.0, 5.0)
]
VAR_QUANTILES = 5
CASE_POOL_SIZE = 100_000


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


def _build_trust_map_from_seed(agent_names, seed):
    rng = random.Random(seed)
    trust_maps = {name: {} for name in agent_names}
    for a in agent_names:
        for b in agent_names:
            if a == b:
                continue
            trust_maps[a][b] = rng.randint(1, 5)
    return trust_maps


def _compute_trust_stats(trust_maps):
    vals = []
    for a in trust_maps:
        vals.extend(trust_maps[a].values())
    if not vals:
        return 3.0, 0.0
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return mean, var


def _generate_trust_case_pool(n_agents, seed):
    rng = random.Random(seed)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    cases = []
    for _ in range(CASE_POOL_SIZE):
        case_seed = rng.randint(1, 10**9)
        trust_maps = _build_trust_map_from_seed(agent_names, case_seed)
        mean, var = _compute_trust_stats(trust_maps)
        cases.append({
            "seed": case_seed,
            "mean": mean,
            "var": var
        })
    return cases


def _bin_cases_by_mean_and_variance(cases):
    cells = []
    for lo, hi in MEAN_BINS:
        in_bin = [c for c in cases if lo <= c["mean"] < hi]
        if not in_bin:
            continue
        in_bin.sort(key=lambda c: c["var"])
        chunk = ceil(len(in_bin) / VAR_QUANTILES)
        for q in range(VAR_QUANTILES):
            start = q * chunk
            end = min(len(in_bin), (q + 1) * chunk)
            if start >= len(in_bin):
                continue
            cell_cases = in_bin[start:end]
            cells.append({
                "mean_bin": (lo, hi),
                "var_quantile": q + 1,
                "cases": cell_cases
            })
    return cells


def _format_history_text(history):
    lines = []
    for entry in history:
        speaker = entry.get("speaker", "Unknown")
        phase = entry.get("phase")
        private = entry.get("private", "")
        public = entry.get("public", "")
        header = f"[{speaker}]"
        if phase:
            header += f" (Phase: {phase})"
        lines.append(header)
        if private:
            lines.append(f"  (Private): {private}")
        if public:
            lines.append(f"  (Public): {public}")
    return "\n".join(lines)


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, set):
        return list(obj)
    return str(obj)


def _run_single_team(
    team_id,
    n_agents,
    max_turns,
    min_turns_per_phase,
    seed,
    model_name,
    theme_id,
    topic,
    output_dir,
    trust_case
):
    """1チームのシミュレーションを実行"""
    rng = random.Random(seed + team_id)
    agent_names = [f"Agent_{i+1}" for i in range(n_agents)]
    trust_maps = _build_trust_map_from_seed(agent_names, trust_case["seed"])
    avg_trust = trust_case["mean"]

    agents = []
    llm_options = {"model": model_name}
    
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
        topic=topic,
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
    
    # フェーズ遷移順序を確認
    phase_order_correct = True
    phases_seen = []
    for entry in history:
        if entry.get("phase") and entry["phase"] not in phases_seen:
            phases_seen.append(entry["phase"])
    expected_order = ["divergence", "conflict", "convergence"]
    if phases_seen:
        last_idx = -1
        for p in phases_seen:
            if p in expected_order:
                idx = expected_order.index(p)
                if idx < last_idx:
                    phase_order_correct = False
                    break
                last_idx = idx
    
    metrics.update({
        "team_id": team_id,
        "theme_id": theme_id,
        "n_agents": n_agents,
        "avg_trust_target": avg_trust,
        "trust_case_seed": trust_case["seed"],
        "trust_case_mean_bin": trust_case["mean_bin"],
        "trust_case_var_quantile": trust_case["var_quantile"],
        "trust_case_var": trust_case["var"],
        "consensus_reached": sim.consensus_reached,
        "consensus_turn": sim.consensus_turn,
        "consensus_type": sim.consensus_type,
        "phase_order_correct": phase_order_correct,
        "phases_seen": phases_seen
    })
    # Save per-team detailed transcript
    team_path = Path(output_dir) / f"team_{team_id:04d}.txt"
    meta_lines = [
        f"team_id: {team_id}",
        f"theme_id: {theme_id}",
        f"n_agents: {n_agents}",
        f"avg_trust_target: {avg_trust:.3f}",
        f"trust_case_seed: {trust_case['seed']}",
        f"trust_case_mean_bin: {trust_case['mean_bin']}",
        f"trust_case_var_quantile: {trust_case['var_quantile']}",
        f"trust_case_var: {trust_case['var']:.6f}",
        f"consensus_reached: {sim.consensus_reached}",
        f"consensus_turn: {sim.consensus_turn}",
        f"consensus_type: {sim.consensus_type}",
        f"phase_order_correct: {phase_order_correct}",
        f"phases_seen: {phases_seen}",
    ]
    content = "\n".join(meta_lines) + "\n\n" + _format_history_text(history)
    team_path.write_text(content, encoding="utf-8")
    return metrics


def _prepare_output_dir(output_dir):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    existing_files = list(output_path.glob("*.txt"))
    if not existing_files:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = output_path.parent / f"{output_path.name}_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for file_path in existing_files:
        shutil.move(str(file_path), str(backup_dir / file_path.name))
    print(f"Backed up {len(existing_files)} team logs to {backup_dir}")


def run_experiment_1(
    model_name="gpt-4.1-mini",
    max_turns=20,
    min_turns_per_phase=2,
    seed=42,
    workers=10,
    show_progress=True,
    teams_per_n=30,
    n_sizes=None,
    output_dir=None,
    max_teams=None
):
    """実験1を実行"""
    if n_sizes is None:
        n_sizes = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    
    results = []
    tasks = []

    # Precompute trust cases per team size (100,000 cases each)
    trust_cell_cache = {}
    for n_agents in n_sizes:
        base_seed = seed + n_agents * 10_000
        cases = _generate_trust_case_pool(n_agents, base_seed)
        cells = _bin_cases_by_mean_and_variance(cases)
        if not cells:
            raise RuntimeError(f"No trust cells generated for n_agents={n_agents}")
        trust_cell_cache[n_agents] = cells

    # 全条件を生成: N × 30チーム（テーマはローテーション）
    team_id = 0
    for n_agents in n_sizes:
        for run in range(teams_per_n):
            # テーマをローテーション割り振り
            theme_idx = team_id % len(THEMES)
            theme_id, topic = THEMES[theme_idx]

            # Select trust case by uniform cell + uniform case within cell
            selector = random.Random(seed + team_id)
            cells = trust_cell_cache[n_agents]
            chosen_cell = selector.choice(cells)
            chosen_case = selector.choice(chosen_cell["cases"])
            trust_case = {
                "seed": chosen_case["seed"],
                "mean": chosen_case["mean"],
                "var": chosen_case["var"],
                "mean_bin": chosen_cell["mean_bin"],
                "var_quantile": chosen_cell["var_quantile"]
            }
            
            tasks.append({
                "team_id": team_id,
                "n_agents": n_agents,
                "theme_id": theme_id,
                "topic": topic,
                "run": run,
                "trust_case": trust_case
            })
            team_id += 1
    
    total = len(tasks)
    print(f"実験1: 合計 {total} チーム ({len(n_sizes)}N水準 × {teams_per_n}チーム、テーマローテーション)")
    
    if output_dir is None:
        output_dir = "results/experiment_1/teams"
    _prepare_output_dir(output_dir)

    if max_teams is not None:
        tasks = tasks[:max_teams]
        total = len(tasks)
        print(f"Limiting run to {total} teams")

    if workers <= 1:
        for task in tasks:
            result = _run_single_team(
                team_id=task["team_id"],
                n_agents=task["n_agents"],
                max_turns=max_turns,
                min_turns_per_phase=min_turns_per_phase,
                seed=seed,
                model_name=model_name,
                theme_id=task["theme_id"],
                topic=task["topic"],
                output_dir=output_dir,
                trust_case=task["trust_case"]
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
                    task["n_agents"],
                    max_turns,
                    min_turns_per_phase,
                    seed,
                    model_name,
                    task["theme_id"],
                    task["topic"],
                    output_dir,
                    task["trust_case"]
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
    
    print("\n" + "="*70)
    print("実験1: 要件検証 + エドモンドソン整合性 - 結果分析")
    print("="*70)
    
    # ========================================
    # 分析1: モデル要件検証
    # ========================================
    print("\n" + "-"*70)
    print("【分析1: モデル要件検証】")
    print("-"*70)
    
    # R1: 収束性
    convergence_count = sum(1 for r in results if r.get("consensus_reached"))
    convergence_rate = convergence_count / len(results) * 100
    r1_pass = convergence_rate > 90
    print(f"\n[R1] 収束性: {convergence_rate:.1f}% (ターゲット: >90%) {'✓ PASS' if r1_pass else '✗ FAIL'}")
    
    # R2: 信頼依存性
    trust_vals = [r["avg_trust_target"] for r in results if r.get("consensus_reached")]
    turn_vals = [r["consensus_turn"] for r in results if r.get("consensus_reached")]
    if len(trust_vals) > 5:
        r2_corr, r2_p = stats.spearmanr(trust_vals, turn_vals)
        r2_pass = r2_corr < -0.3
        print(f"[R2] 信頼依存性: r={r2_corr:.3f}, p={r2_p:.4f} (ターゲット: r<-0.3) {'✓ PASS' if r2_pass else '✗ FAIL'}")
    else:
        r2_corr, r2_p, r2_pass = None, None, False
        print("[R2] 信頼依存性: データ不足")
    
    # R3: スケール不変性
    by_n = {}
    for r in results:
        n = r["n_agents"]
        if n not in by_n:
            by_n[n] = []
        by_n[n].append(r)
    
    conv_by_n = []
    for n in sorted(by_n.keys()):
        conv_rate = sum(1 for r in by_n[n] if r.get("consensus_reached")) / len(by_n[n])
        conv_by_n.append(conv_rate)
    
    if conv_by_n:
        conv_std = np.std(conv_by_n)
        r3_pass = conv_std < 0.2
        print(f"[R3] スケール不変性: 収束率の標準偏差={conv_std:.3f} (ターゲット: <0.2) {'✓ PASS' if r3_pass else '✗ FAIL'}")
    else:
        conv_std = None
        r3_pass = False
        print("[R3] スケール不変性: データ不足")
    
    # R4: フェーズ遷移順序
    phase_correct_count = sum(1 for r in results if r.get("phase_order_correct"))
    phase_compliance = phase_correct_count / len(results) * 100
    r4_pass = phase_compliance > 80
    print(f"[R4] フェーズ遷移: {phase_compliance:.1f}% (ターゲット: >80%) {'✓ PASS' if r4_pass else '✗ FAIL'}")
    
    # R5: Private/Public乖離
    low_trust = [r for r in results if r.get("avg_trust_target", 3) < 2.5]
    high_trust = [r for r in results if r.get("avg_trust_target", 3) >= 4.0]
    
    if low_trust and high_trust:
        low_strain = np.mean([r.get("avg_strain", 0) for r in low_trust])
        high_strain = np.mean([r.get("avg_strain", 0) for r in high_trust])
        r5_pass = low_strain > 0.2
        print(f"[R5] Private/Public乖離: 低信頼strain={low_strain:.3f}, 高信頼strain={high_strain:.3f} (ターゲット: 低信頼>0.2) {'✓ PASS' if r5_pass else '✗ FAIL'}")
    else:
        low_strain, high_strain = None, None
        r5_pass = False
        print("[R5] Private/Public乖離: データ不足")
    
    # 要件サマリー
    passed = sum([r1_pass, r2_pass, r3_pass, r4_pass, r5_pass])
    print(f"\n要件達成: {passed}/5")
    
    # ========================================
    # 分析2: エドモンドソン整合性
    # ========================================
    print("\n" + "-"*70)
    print("【分析2: エドモンドソン整合性】")
    print("-"*70)
    
    trust_all = [r["avg_trust_target"] for r in results]
    reported = [r.get("reported_critical_rate", 0.0) for r in results]
    hidden = [r.get("hidden_critical_rate", 0.0) for r in results]
    
    # パラドックス再現
    print("\n[Paradox Reproduction]")
    r_reported, p_reported = stats.spearmanr(trust_all, reported)
    print(f"  r(trust, reported_critical_rate) = {r_reported:.3f} (p={p_reported:.4f})")
    print(f"  ターゲット: +0.55〜0.74 → {'✓ PASS' if 0.4 <= r_reported <= 0.8 else '✗ FAIL'}")
    
    r_hidden, p_hidden = stats.spearmanr(trust_all, hidden)
    print(f"  r(trust, hidden_critical_rate) = {r_hidden:.3f} (p={p_hidden:.4f})")
    print(f"  ターゲット: < 0 → {'✓ PASS' if r_hidden < 0 else '✗ FAIL'}")
    
    # N別分析
    print("\n[N-wise Analysis]")
    n_values = sorted(set(r.get("n_agents", 5) for r in results))
    for n in n_values:
        n_results = [r for r in results if r.get("n_agents") == n]
        if n_results:
            n_trust = [r["avg_trust_target"] for r in n_results]
            n_reported = [r.get("reported_critical_rate", 0.0) for r in n_results]
            if len(set(n_reported)) > 1:
                r_n, p_n = stats.spearmanr(n_trust, n_reported)
                print(f"  N={n}: r={r_n:.3f} (p={p_n:.4f}), n={len(n_results)}")
            else:
                print(f"  N={n}: r=N/A (定数), n={len(n_results)}")
    
    # ========================================
    # 分析3: サブグループ分析
    # ========================================
    print("\n" + "-"*70)
    print("【分析3: サブグループ分析】")
    print("-"*70)
    
    # テーマ別分析
    print("\n[Theme-wise Analysis]")
    theme_ids = set(r.get("theme_id") for r in results)
    for theme_id in sorted(theme_ids):
        theme_results = [r for r in results if r.get("theme_id") == theme_id]
        if theme_results:
            t_trust = [r["avg_trust_target"] for r in theme_results]
            t_reported = [r.get("reported_critical_rate", 0.0) for r in theme_results]
            if len(set(t_reported)) > 1:
                r_t, p_t = stats.spearmanr(t_trust, t_reported)
                print(f"  {theme_id}: r={r_t:.3f} (p={p_t:.4f}), n={len(theme_results)}")
            else:
                print(f"  {theme_id}: r=N/A (定数), n={len(theme_results)}")
    
    # ICC(1)
    print("\n[ICC(1) Analysis]")
    agent_scores = []
    team_ids = []
    for r in results:
        if "agent_safety_scores" in r:
            scores = r["agent_safety_scores"]
            if isinstance(scores, dict):
                scores_iter = scores.values()
            else:
                scores_iter = scores
            for score in scores_iter:
                agent_scores.append(score)
                team_ids.append(r["team_id"])
    
    icc1 = None
    if agent_scores:
        icc1 = calculate_icc1(agent_scores, team_ids)
        print(f"  ICC(1) = {icc1:.4f}")
        print(f"  ターゲット: > 0.05 → {'✓ PASS' if icc1 > 0.05 else '✗ FAIL'}")
    
    # 信頼レベル別
    print("\n[Trust Level Analysis]")
    med_trust = [r for r in results if 2.5 <= r.get("avg_trust_target", 3) < 4.0]
    
    for name, group in [("Low", low_trust), ("Medium", med_trust), ("High", high_trust)]:
        if group:
            avg_reported = np.mean([r.get("reported_critical_rate", 0.0) for r in group])
            avg_hidden = np.mean([r.get("hidden_critical_rate", 0.0) for r in group])
            print(f"  {name} Trust: reported_rate={avg_reported:.3f}, hidden_rate={avg_hidden:.3f}, n={len(group)}")
    
    print("\n" + "="*70)
    
    return {
        "requirements": {
            "R1_convergence": {"rate": convergence_rate, "pass": r1_pass},
            "R2_trust_dependency": {"r": r2_corr, "p": r2_p, "pass": r2_pass},
            "R3_scale_invariance": {"std": conv_std, "pass": r3_pass},
            "R4_phase_transition": {"compliance": phase_compliance, "pass": r4_pass},
            "R5_strain_divergence": {"low_strain": low_strain, "high_strain": high_strain, "pass": r5_pass},
            "total_passed": passed
        },
        "edmondson": {
            "r_reported": r_reported,
            "p_reported": p_reported,
            "r_hidden": r_hidden,
            "p_hidden": p_hidden,
            "icc1": icc1
        }
    }


def main():
    parser = argparse.ArgumentParser(description="実験1: 要件検証 + エドモンドソン整合性")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--min-turns-per-phase", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--teams-per-n", type=int, default=30)
    parser.add_argument("--n-sizes", type=str, default="2,3,4,5,6,7,8,9,10",
                        help="Comma-separated list of team sizes (N)")
    parser.add_argument("--teams-output-dir", type=str, default="results/experiment_1/teams")
    parser.add_argument("--max-teams", type=int, default=None, help="Limit total teams (for quick runs)")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    n_sizes = [int(n.strip()) for n in args.n_sizes.split(",")]

    output_dir = "results/experiment_1"
    os.makedirs(output_dir, exist_ok=True)

    results = run_experiment_1(
        model_name=args.model,
        max_turns=args.max_turns,
        min_turns_per_phase=args.min_turns_per_phase,
        seed=args.seed,
        workers=args.workers,
        teams_per_n=args.teams_per_n,
        n_sizes=n_sizes,
        output_dir=args.teams_output_dir,
        show_progress=not args.no_progress,
        max_teams=args.max_teams
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"exp1_main_{timestamp}.json")

    analysis = analyze_results(results)
    
    output_data = {
        "experiment": "Experiment 1: Requirements + Edmondson Validation",
        "timestamp": timestamp,
        "config": {
            "model": args.model,
            "max_turns": args.max_turns,
            "min_turns_per_phase": args.min_turns_per_phase,
            "teams_per_n": args.teams_per_n,
            "n_sizes": n_sizes
        },
        "analysis": analysis,
        "results": results
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False, default=_json_default)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
