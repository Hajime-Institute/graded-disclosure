"""
統合実験実行スクリプト (Full Experiment)
自律的収束モデルに基づき、全条件でのシミュレーションを並列実行する。
"""
from src.experiment import ExperimentRunner
from src.agents import CognitiveAgent
from src.phased_simulation import PhasedRoundTable
from src.observer import Observer
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
import sys
import io
import os
import networkx as nx
import random
from tqdm import tqdm

# 実験設定
N_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
DIVERSITIES = ["High", "Low"]
TOPOLOGIES = ["All High", "All Low", "Mixed", "Link-Low", "User-Low"]
TOPICS = [
    {"name": "Aroma Candle", "prompt": "Develop a catchphrase for a new Aroma Candle. Target: B2B Salons vs B2C Individuals."},
    {"name": "Company Trip", "prompt": "Decide on the destination for the company trip. Option A: Asia (Relaxing, Food). Option B: Europe (Sightseeing, History). Budget is limited."}
]
TRIALS_PER_SETTING = 10 # 本番設定

def run_single_task(task_id, config):
    """単一の実験タスクを実行"""
    task_info = f"[Task {task_id}] "
    
    # stdoutをキャプチャして抑制
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    
    try:
        n = config['n']
        diversity = config['diversity']
        topology = config['topology']
        topic = config['topic']
        trial = config['trial']
        
        # ExperimentRunnerのメソッドを再利用せず、ここで直接構築して柔軟性を高める
        runner = ExperimentRunner()
        
        # 1. Setup Agents
        agent_names = [f"Agent_{chr(65+i)}" for i in range(n)]
        profiles = runner._assign_personalities(diversity, n)
        trust_maps = runner._create_trust_graph(topology, agent_names)
        
        # Calculate Network Metrics
        network_metrics = runner._calculate_network_metrics(trust_maps, agent_names)
        
        agents = []
        for i, name in enumerate(agent_names):
            agents.append(CognitiveAgent(
                name=name,
                role="Member",
                big_five=profiles[i],
                trust_map=trust_maps[name]
            ))
        
        # 2. Run Simulation (Autonomous Mode)
        rt = PhasedRoundTable(
            topic['prompt'], 
            agents, 
            task_type="general",
            enable_observer=True,
            intervention_threshold=1.0 # 介入なし
        )
        rt.max_turns = 20
        
        history = rt.run_simulation()
        
        # 3. Analyze
        analyzed_history, total_strain = runner.observer.analyze_history(history)
        consensus_reached = rt.consensus_reached
        consensus_turns = rt.consensus_turn if consensus_reached else rt.max_turns
        
        result = {
            "n": n,
            "topic": topic['name'],
            "diversity": diversity,
            "topology": topology,
            "network_metrics": network_metrics,
            "trial": trial,
            "consensus_reached": consensus_reached,
            "consensus_turns": consensus_turns,
            "total_strain": total_strain,
            "final_phase": rt.current_phase,
            # "history": analyzed_history # 容量節約のため履歴は除外するか、最小限にする
        }
        
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        # 完了ログを即時出力 (tqdmと競合しないよう行頭クリアはしないが、改行して表示)
        # print(f"{task_info}✅ Completed: N={n}, Div={diversity}, Topo={topology} -> Turns={consensus_turns}, Strain={total_strain:.3f}", flush=True)
        return result
        
    except Exception as e:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        print(f"{task_info}❌ Error: {e}", flush=True)
        return None

def run_full_experiment(num_threads=5):
    print("=" * 80)
    print("🚀 Starting Full Experiment (Autonomous Model)")
    print("=" * 80)
    
    tasks = []
    task_id = 0
    
    # タスク生成
    for n in N_VALUES:
        for topic in TOPICS:
            for diversity in DIVERSITIES:
                for topology in TOPOLOGIES:
                    for trial in range(TRIALS_PER_SETTING):
                        task_id += 1
                        config = {
                            "n": n,
                            "topic": topic,
                            "diversity": diversity,
                            "topology": topology,
                            "trial": trial
                        }
                        tasks.append((task_id, config))
    
    print(f"Total Tasks: {len(tasks)}")
    print(f"Threads: {num_threads}")
    print("Starting execution... (Progress will be shown below)", flush=True)
    
    results = []
    start_time = time.time()
    total_tasks = len(tasks)
    completed_count = 0
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_task = {
            executor.submit(run_single_task, tid, cfg): tid 
            for tid, cfg in tasks
        }
        
        # tqdmを使わず、単純なprintで進捗表示
        for future in as_completed(future_to_task):
            res = future.result()
            completed_count += 1
            
            # 進捗バー風の表示
            percent = (completed_count / total_tasks) * 100
            bar_length = 30
            filled_length = int(bar_length * completed_count // total_tasks)
            bar = '█' * filled_length + '-' * (bar_length - filled_length)
            
            elapsed = time.time() - start_time
            avg_time = elapsed / completed_count
            remaining = avg_time * (total_tasks - completed_count)
            
            # \r で行頭に戻って上書き (キャリッジリターン)
            sys.stdout.write(f"\rProgress: |{bar}| {completed_count}/{total_tasks} ({percent:.1f}%) [Ela: {elapsed:.0f}s, Rem: {remaining:.0f}s]")
            sys.stdout.flush()
            
            if res:
                results.append(res)
    
    print() # 最後に改行
    elapsed = time.time() - start_time
    print(f"\n✅ All tasks completed in {elapsed:.1f}s")
    
    # 保存
    os.makedirs("data/logs", exist_ok=True)
    with open("data/logs/full_experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to data/logs/full_experiment_results.json")

if __name__ == "__main__":
    # 引数でスレッド数指定可
    threads = 5
    if len(sys.argv) > 1:
        threads = int(sys.argv[1])
    run_full_experiment(threads)

