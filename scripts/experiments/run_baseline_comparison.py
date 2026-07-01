"""
比較実験実行スクリプト
3つのベースラインと提案手法を比較
"""
from src.baseline_agents import SimpleABMAgent
from src.baseline_simulation import SimpleABMRoundTable
from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.observer import Observer
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
import sys
import io

def run_simple_abm_simulation(config, verbose=False, task_id=None):
    """簡易ABMベースラインの実行"""
    task_info = f"[Task {task_id}] " if task_id else ""
    
    # 開始メッセージを表示（stdoutリダイレクト前に）
    print(f"{task_info}🚀 Starting Simple ABM: {config.get('test_name', 'Unknown')}", flush=True)
    
    if not verbose:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
    
    try:
        agents_config = config['agents_config']
        topic = config['topic']
        
        # SimpleABMAgentを作成
        agents = []
        for agent_cfg in agents_config:
            agents.append(SimpleABMAgent(
                name=agent_cfg['name'],
                trust_map=agent_cfg['trust_map']
            ))
        
        # SimpleABMRoundTableで実行
        simulation = SimpleABMRoundTable(
            topic=topic,
            agents=agents,
            max_turns=config.get('max_turns', 20)
        )
        
        start_time = time.time()
        print(f"{task_info}⏳ Running simulation...", flush=True)
        history = simulation.run_simulation()
        elapsed_time = time.time() - start_time
        print(f"{task_info}✅ Simulation completed in {elapsed_time:.1f}s", flush=True)
        
        # ObserverでStrainを計算（Private=Publicなので常に0になるはず）
        observer = Observer()
        analyzed_history, total_strain = observer.analyze_history(history)
        
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        # 合意形成の情報を取得
        consensus_reached = simulation.consensus_reached
        consensus_turn = simulation.consensus_turn
        consensus_type = simulation.consensus_type
        
        return {
            "method": "Simple ABM",
            "test_name": config['test_name'],
            "trust_scenario": config.get('trust_scenario', 'unknown'),
            "success": True,
            "elapsed_time": elapsed_time,
            "total_turns": len(history) // len(agents) if agents else 0,
            "total_strain": total_strain,
            "interventions": 0,  # ABMではObserverなし
            "phase_transitions": 0,  # フェーズ管理なし
            "final_phase": "N/A",
            "consensus_reached": consensus_reached,
            "consensus_type": consensus_type,
            "consensus_turn": consensus_turn,
            "fake_consensus_detections": 0,  # ABMでは検出不可
            "intervention_effectiveness": {
                "avg_strain_reduction": 0.0,
                "consensus_rate_after_intervention": 0.0
            },
            "history": analyzed_history
        }
        
    except Exception as e:
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        return {
            "method": "Simple ABM",
            "test_name": config['test_name'],
            "success": False,
            "error": str(e),
            "elapsed_time": 0
        }

def run_no_observer_simulation(config, verbose=False, task_id=None):
    """Observerなしバージョンの実行"""
    task_info = f"[Task {task_id}] " if task_id else ""
    
    # 開始メッセージを表示（stdoutリダイレクト前に）
    print(f"{task_info}🚀 Starting No Observer: {config.get('test_name', 'Unknown')}", flush=True)
    
    if not verbose:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
    
    try:
        agents_config = config['agents_config']
        topic = config['topic']
        
        # CognitiveAgentを作成
        agents = []
        for agent_cfg in agents_config:
            agents.append(CognitiveAgent(
                name=agent_cfg['name'],
                role=agent_cfg['role'],
                big_five=agent_cfg['big_five'],
                trust_map=agent_cfg['trust_map']
            ))
        
        # PhasedRoundTableでObserver無効
        simulation = PhasedRoundTable(
            topic=topic,
            agents=agents,
            task_type=config.get('task_type', 'general'),
            min_turns_per_phase=config.get('min_turns_per_phase', 2),
            enable_observer=False,  # Observer無効
            intervention_threshold=0.5
        )
        simulation.max_turns = config.get('max_turns', 20)
        
        start_time = time.time()
        print(f"{task_info}⏳ Running simulation (LLM calls may take time)...", flush=True)
        history = simulation.run_simulation()
        elapsed_time = time.time() - start_time
        print(f"{task_info}✅ Simulation completed in {elapsed_time:.1f}s", flush=True)
        
        # ObserverでStrainを計算（後から分析）
        observer = Observer()
        analyzed_history, total_strain = observer.analyze_history(history)
        
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        # 合意形成の情報を取得
        consensus_reached = simulation.consensus_reached
        consensus_turn = simulation.consensus_turn
        consensus_type = simulation.consensus_type
        
        return {
            "method": "No Observer",
            "test_name": config['test_name'],
            "trust_scenario": config.get('trust_scenario', 'unknown'),
            "success": True,
            "elapsed_time": elapsed_time,
            "total_turns": len(history) // len(agents) if agents else 0,
            "total_strain": total_strain,
            "interventions": 0,  # Observerなし
            "phase_transitions": len(simulation.phase_history),
            "final_phase": simulation.current_phase,
            "consensus_reached": consensus_reached,
            "consensus_type": consensus_type,
            "consensus_turn": consensus_turn,
            "fake_consensus_detections": 0,  # Observerなしのため検出不可
            "intervention_effectiveness": {
                "avg_strain_reduction": 0.0,
                "consensus_rate_after_intervention": 0.0
            },
            "history": analyzed_history
        }
        
    except Exception as e:
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        return {
            "method": "No Observer",
            "test_name": config['test_name'],
            "success": False,
            "error": str(e),
            "elapsed_time": 0
        }

def run_proposed_method_simulation(config, verbose=False, task_id=None):
    """提案手法（Observerあり）の実行"""
    task_info = f"[Task {task_id}] " if task_id else ""
    
    # 開始メッセージを表示（stdoutリダイレクト前に）
    print(f"{task_info}🚀 Starting Proposed (Observer): {config.get('test_name', 'Unknown')}", flush=True)
    
    if not verbose:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
    
    try:
        agents_config = config['agents_config']
        topic = config['topic']
        
        # CognitiveAgentを作成
        agents = []
        for agent_cfg in agents_config:
            agents.append(CognitiveAgent(
                name=agent_cfg['name'],
                role=agent_cfg['role'],
                big_five=agent_cfg['big_five'],
                trust_map=agent_cfg['trust_map']
            ))
        
        # PhasedRoundTableでObserver有効
        simulation = PhasedRoundTable(
            topic=topic,
            agents=agents,
            task_type=config.get('task_type', 'general'),
            min_turns_per_phase=config.get('min_turns_per_phase', 2),
            enable_observer=True,  # Observer有効
            intervention_threshold=0.5
        )
        simulation.max_turns = config.get('max_turns', 20)
        
        start_time = time.time()
        print(f"{task_info}⏳ Running simulation (LLM calls may take time)...", flush=True)
        history = simulation.run_simulation()
        elapsed_time = time.time() - start_time
        print(f"{task_info}✅ Simulation completed in {elapsed_time:.1f}s", flush=True)
        
        # ObserverでStrainを計算
        observer = Observer()
        analyzed_history, total_strain = observer.analyze_history(history)
        
        # Observerの介入履歴
        interventions = 0
        fake_consensus_detections = 0
        intervention_effectiveness = {
            "avg_strain_reduction": 0.0,
            "consensus_rate_after_intervention": 0.0
        }
        
        if simulation.observer:
            observer_summary = simulation.observer.get_intervention_summary()
            interventions = observer_summary['total_interventions']
            
            # Fake Consensus検出回数を計算
            for intervention in observer_summary['history']:
                if intervention.get('violation', {}).get('reason', ''):
                    fake_consensus_detections += 1
            
            # 介入効果を計算
            if observer_summary['history']:
                strain_reductions = []
                consensus_after_count = 0
                for intervention in observer_summary['history']:
                    strain_before = intervention.get('strain_before', 0.0)
                    strain_after = intervention.get('strain_after')
                    if strain_after is not None:
                        reduction = strain_before - strain_after
                        if reduction > 0:
                            strain_reductions.append(reduction)
                    if intervention.get('consensus_after', False):
                        consensus_after_count += 1
                
                if strain_reductions:
                    intervention_effectiveness["avg_strain_reduction"] = sum(strain_reductions) / len(strain_reductions)
                intervention_effectiveness["consensus_rate_after_intervention"] = consensus_after_count / len(observer_summary['history'])
        
        # 合意形成の情報を取得
        consensus_reached = simulation.consensus_reached
        consensus_turn = simulation.consensus_turn
        consensus_type = simulation.consensus_type
        
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        return {
            "method": "Proposed (Observer)",
            "test_name": config['test_name'],
            "trust_scenario": config.get('trust_scenario', 'unknown'),
            "success": True,
            "elapsed_time": elapsed_time,
            "total_turns": len(history) // len(agents) if agents else 0,
            "total_strain": total_strain,
            "interventions": interventions,
            "phase_transitions": len(simulation.phase_history),
            "final_phase": simulation.current_phase,
            "consensus_reached": consensus_reached,
            "consensus_type": consensus_type,
            "consensus_turn": consensus_turn,
            "fake_consensus_detections": fake_consensus_detections,
            "intervention_effectiveness": intervention_effectiveness,
            "history": analyzed_history
        }
        
    except Exception as e:
        if not verbose:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        return {
            "method": "Proposed (Observer)",
            "test_name": config['test_name'],
            "success": False,
            "error": str(e),
            "elapsed_time": 0
        }

def create_test_configs():
    """テスト設定を作成（高摩擦、低摩擦、混合の3つのシナリオ）"""
    configs = []
    
    # 高摩擦環境の設定（Fake Consensusが発生しやすい）
    high_friction_config = {
        "test_name": "High Friction Scenario",
        "trust_scenario": "high_friction",
        "agents_config": [
            {
                "name": "Agent_A",
                "role": "Authoritative Leader",
                "big_five": {"Openness": "Low", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "Low", "Neuroticism": "Low"},
                "trust_map": {"Agent_B": 1, "Agent_C": 2}
            },
            {
                "name": "Agent_B",
                "role": "Subordinate",
                "big_five": {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "Low", "Agreeableness": "High", "Neuroticism": "High"},
                "trust_map": {"Agent_A": 1, "Agent_C": 3}
            },
            {
                "name": "Agent_C",
                "role": "Subordinate",
                "big_five": {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "Low", "Agreeableness": "High", "Neuroticism": "High"},
                "trust_map": {"Agent_A": 1, "Agent_B": 2}
            }
        ],
        "topic": "Decide on IT Project priorities: Quality vs Cost vs Speed. We are behind schedule.",
        "task_type": "general",
        "min_turns_per_phase": 2,
        "max_turns": 20
    }
    configs.append(high_friction_config)
    
    # 低摩擦環境の設定（心理的安全性が高い）
    low_friction_config = {
        "test_name": "Low Friction Scenario",
        "trust_scenario": "low_friction",
        "agents_config": [
            {
                "name": "Agent_A",
                "role": "Collaborative Leader",
                "big_five": {"Openness": "High", "Conscientiousness": "High", "Extraversion": "Moderate", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_B": 4, "Agent_C": 5}
            },
            {
                "name": "Agent_B",
                "role": "Team Member",
                "big_five": {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_A": 5, "Agent_C": 4}
            },
            {
                "name": "Agent_C",
                "role": "Team Member",
                "big_five": {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "Moderate", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_A": 5, "Agent_B": 4}
            }
        ],
        "topic": "Decide on IT Project priorities: Quality vs Cost vs Speed. We are behind schedule.",
        "task_type": "general",
        "min_turns_per_phase": 2,
        "max_turns": 20
    }
    configs.append(low_friction_config)
    
    # 混合環境の設定（一部が低信頼、一部が高信頼）
    mixed_config = {
        "test_name": "Mixed Trust Scenario",
        "trust_scenario": "mixed",
        "agents_config": [
            {
                "name": "Agent_A",
                "role": "Leader",
                "big_five": {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "Moderate", "Neuroticism": "Low"},
                "trust_map": {"Agent_B": 2, "Agent_C": 5}
            },
            {
                "name": "Agent_B",
                "role": "Team Member",
                "big_five": {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "Low", "Agreeableness": "High", "Neuroticism": "Moderate"},
                "trust_map": {"Agent_A": 5, "Agent_C": 2}
            },
            {
                "name": "Agent_C",
                "role": "Team Member",
                "big_five": {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "Moderate", "Agreeableness": "High", "Neuroticism": "Low"},
                "trust_map": {"Agent_A": 5, "Agent_B": 5}
            }
        ],
        "topic": "Decide on IT Project priorities: Quality vs Cost vs Speed. We are behind schedule.",
        "task_type": "general",
        "min_turns_per_phase": 2,
        "max_turns": 20
    }
    configs.append(mixed_config)
    
    return configs

def run_comparison_experiment(num_trials=10, num_threads=5, verbose=False):
    """
    比較実験を実行
    
    Args:
        num_trials: 各ベースラインの試行回数
        num_threads: 並列実行スレッド数
        verbose: 詳細出力を表示するか
    """
    print("=" * 80)
    print("🔬 Baseline Comparison Experiment")
    print("=" * 80)
    print(f"Methods: Simple ABM, No Observer, Proposed (Observer)")
    print(f"Trials per method: {num_trials}")
    print(f"Threads: {num_threads}\n")
    
    test_configs = create_test_configs()
    
    # 全タスクを準備
    all_tasks = []
    for config in test_configs:
        for trial in range(num_trials):
            # Simple ABM
            all_tasks.append(("simple_abm", {**config, "test_name": f"{config['test_name']} (Trial {trial+1})"}))
            # No Observer
            all_tasks.append(("no_observer", {**config, "test_name": f"{config['test_name']} (Trial {trial+1})"}))
            # Proposed
            all_tasks.append(("proposed", {**config, "test_name": f"{config['test_name']} (Trial {trial+1})"}))
    
    print(f"Total tasks: {len(all_tasks)}")
    print(f"  - Simple ABM: {num_trials} trials")
    print(f"  - No Observer: {num_trials} trials")
    print(f"  - Proposed (Observer): {num_trials} trials")
    print("\n" + "=" * 80)
    print("🚀 Starting experiments...")
    print("=" * 80 + "\n")
    
    # 並列実行
    results = []
    start_time = time.time()
    method_counts = {"Simple ABM": 0, "No Observer": 0, "Proposed (Observer)": 0}
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_task = {}
        
        # 全タスクを送信
        print(f"📤 Submitting {len(all_tasks)} tasks to thread pool...\n")
        task_counter = 0
        for method, config in all_tasks:
            task_counter += 1
            if method == "simple_abm":
                future = executor.submit(run_simple_abm_simulation, config, verbose, task_counter)
            elif method == "no_observer":
                future = executor.submit(run_no_observer_simulation, config, verbose, task_counter)
            elif method == "proposed":
                future = executor.submit(run_proposed_method_simulation, config, verbose, task_counter)
            else:
                continue
            
            future_to_task[future] = (method, config, task_counter)
        
        print(f"✅ All tasks submitted. Running with {num_threads} threads...\n")
        
        # 完了したタスクから結果を取得
        completed = 0
        running_tasks = len(all_tasks)
        last_progress_time = time.time()
        
        for future in as_completed(future_to_task):
            completed += 1
            running_tasks -= 1
            method, config, task_id = future_to_task[future]
            
            try:
                result = future.result()
                results.append(result)
                
                # メソッド別カウント
                method_name = result.get('method', method)
                if method_name in method_counts:
                    method_counts[method_name] += 1
                
                status = "✅" if result.get('success', False) else "❌"
                elapsed = result.get('elapsed_time', 0)
                turns = result.get('total_turns', 0)
                strain = result.get('total_strain', 0)
                interventions = result.get('interventions', 0)
                
                # 進捗表示
                progress_pct = (completed / len(all_tasks)) * 100
                elapsed_total = time.time() - start_time
                avg_time_per_task = elapsed_total / completed if completed > 0 else 0
                estimated_remaining = avg_time_per_task * running_tasks if running_tasks > 0 else 0
                
                print(f"[{completed:2d}/{len(all_tasks)}] ({progress_pct:5.1f}%) {status} {result['method']:<25} | "
                      f"Time: {elapsed:5.1f}s | Turns: {turns:2d} | Strain: {strain:.3f} | Interventions: {interventions}")
                print(f"    ⏱️  Total: {elapsed_total:.1f}s | Remaining: ~{estimated_remaining:.0f}s | Running: {running_tasks}", flush=True)
                
                last_progress_time = time.time()
                
            except Exception as e:
                print(f"[{completed:2d}/{len(all_tasks)}] ❌ Task {task_id} {method:<25} | Error: {str(e)[:60]}", flush=True)
                results.append({
                    "method": method,
                    "test_name": config.get('test_name', 'Unknown'),
                    "success": False,
                    "error": str(e)
                })
    
    total_time = time.time() - start_time
    
    # 結果を保存
    output_file = "baseline_comparison_results.json"
    
    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]
    
    print("\n" + "=" * 80)
    print("📊 Experiment Summary")
    print("=" * 80)
    print(f"Total tasks: {len(all_tasks)}")
    print(f"  ✅ Successful: {len(successful)}")
    print(f"  ❌ Failed: {len(failed)}")
    print(f"Total execution time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Average time per task: {total_time/len(all_tasks):.1f}s")
    print("\nMethod breakdown:")
    for method_name, count in method_counts.items():
        method_results = [r for r in successful if r.get('method') == method_name]
        print(f"  {method_name}: {len(method_results)}/{num_trials} successful")
    
    with open(output_file, 'w') as f:
        json.dump({
            "summary": {
                "total_tasks": len(all_tasks),
                "successful": len(successful),
                "failed": len(failed),
                "total_time": total_time,
                "num_threads": num_threads,
                "num_trials": num_trials,
                "method_counts": method_counts
            },
            "results": results
        }, f, indent=2)
    
    print(f"\n📄 Results saved to: {output_file}")
    print("=" * 80)
    
    return results

if __name__ == "__main__":
    import sys
    
    num_trials = 10
    num_threads = 5
    verbose = False
    
    if len(sys.argv) > 1:
        num_trials = int(sys.argv[1])
    if len(sys.argv) > 2:
        num_threads = int(sys.argv[2])
    if len(sys.argv) > 3:
        verbose = sys.argv[3].lower() in ['true', '1', 'yes', 'v', 'verbose']
    
    print(f"\n🚀 Starting baseline comparison experiment")
    print(f"   Trials per method: {num_trials}")
    print(f"   Threads: {num_threads}\n")
    
    try:
        results = run_comparison_experiment(num_trials=num_trials, num_threads=num_threads, verbose=verbose)
        
        successful = [r for r in results if r.get('success', False)]
        if len(successful) == len(results):
            print("\n✅ All experiments completed successfully!")
        else:
            print(f"\n⚠️  {len(successful)}/{len(results)} experiments completed successfully")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Experiment interrupted by user")
        exit(130)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

