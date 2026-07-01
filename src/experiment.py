import json
import os
import time
from .simulation import RoundTable
from .phased_simulation import PhasedRoundTable
from .observer import Observer

from .agents import CognitiveAgent
import random
import networkx as nx

class ExperimentRunner:
    def __init__(self, output_dir="data/logs"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        self.observer = Observer()

    def _calculate_network_metrics(self, trust_maps, agent_names):
        """
        Calculates network metrics for the trust graph.
        """
        G = nx.DiGraph()
        G.add_nodes_from(agent_names)
        
        for p1, targets in trust_maps.items():
            for p2, trust_level in targets.items():
                # 重み付きエッジとして追加（信頼レベル）
                G.add_edge(p1, p2, weight=trust_level)
        
        try:
            # 基本的な指標
            density = nx.density(G)
            reciprocity = nx.reciprocity(G)
            
            # 平均クラスタ係数 (有向グラフ)
            try:
                avg_clustering = nx.average_clustering(G)
            except:
                avg_clustering = 0.0
                
            # 次数中心性の分散（影響力の偏り）
            in_degree = dict(G.in_degree(weight='weight'))
            out_degree = dict(G.out_degree(weight='weight'))
            
            in_degree_values = list(in_degree.values())
            if len(in_degree_values) > 1:
                in_degree_variance = sum((x - sum(in_degree_values)/len(in_degree_values))**2 for x in in_degree_values) / len(in_degree_values)
            else:
                in_degree_variance = 0.0
                
            # 平均信頼レベル
            weights = [d['weight'] for u, v, d in G.edges(data=True)]
            avg_trust = sum(weights) / len(weights) if weights else 0
            
            return {
                "density": density,
                "reciprocity": reciprocity,
                "avg_clustering": avg_clustering,
                "in_degree_variance": in_degree_variance,
                "avg_trust": avg_trust
            }
        except Exception as e:
            print(f"Error calculating network metrics: {e}")
            return {}

    def _assign_personalities(self, diversity, n):
        """
        Generates Big Five profiles.
        High Diversity: Mix of extremes.
        Medium Diversity: Moderate differences.
        Low Diversity: All similar.
        """
        profiles = []
        if diversity == "High":
            base_profiles = [
                {"Openness": "High", "Conscientiousness": "Low", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Low"}, 
                {"Openness": "Low", "Conscientiousness": "High", "Extraversion": "Low", "Agreeableness": "Low", "Neuroticism": "High"},
                {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Low"},
                {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "Low", "Agreeableness": "High", "Neuroticism": "High"},
                {"Openness": "Low", "Conscientiousness": "High", "Extraversion": "High", "Agreeableness": "Low", "Neuroticism": "Low"}
            ]
            for i in range(n):
                profiles.append(base_profiles[i % len(base_profiles)])
        elif diversity == "Medium":
            # Less extreme variations
            base_profiles = [
                {"Openness": "High", "Conscientiousness": "Moderate", "Extraversion": "Moderate", "Agreeableness": "High", "Neuroticism": "Low"}, 
                {"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "Low", "Agreeableness": "Moderate", "Neuroticism": "Moderate"},
                {"Openness": "Moderate", "Conscientiousness": "Moderate", "Extraversion": "High", "Agreeableness": "High", "Neuroticism": "Low"}
            ]
            for i in range(n):
                profiles.append(base_profiles[i % len(base_profiles)])
        else:
            # Low Diversity: Everyone is "Professional"
            for i in range(n):
                profiles.append({"Openness": "Moderate", "Conscientiousness": "High", "Extraversion": "Moderate", "Agreeableness": "Moderate", "Neuroticism": "Low"})
        return profiles

    def _create_trust_graph(self, topology, agent_names):
        """
        Generates the trust map for each agent.
        topology: "All High", "All Low", "Mixed", "Link-Low", "User-Low"
        """
        trust_maps = {name: {} for name in agent_names}
        
        for p1 in agent_names:
            for p2 in agent_names:
                if p1 == p2: continue
                
                val = 3 # Default
                
                if topology == "All High":
                    val = 5
                elif topology == "All Low":
                    val = random.choice([1, 2])
                elif topology == "Mixed":
                    val = random.choice([1, 3, 5])
                elif topology == "Link-Low":
                    # Everyone trusts everyone (5), except Agent A -> Agent B is 1
                    val = 5
                    if p1 == agent_names[0] and p2 == agent_names[1]:
                        val = 1
                elif topology == "User-Low":
                    # Agent A is distrusted by everyone (1), others trust each other (5)
                    if p2 == agent_names[0]:
                        val = 1
                    else:
                        val = 5
                
                trust_maps[p1][p2] = val
        return trust_maps

    def run_experiment(
        self,
        trials_per_setting=1,
        n_values=None,
        diversities=None,
        topologies=None,
        use_phased=True,
        enable_observer=True,
        model_name=None,
        max_turns=20,
        min_turns_per_phase=2,
        intervention_threshold=1.0,
        llm_options=None,
        parallel_agents=False,
        observer_mode="full"
    ): 
        results = []
        
        # Experimental Conditions (Defaults)
        if n_values is None: n_values = [2, 3, 5]
        if diversities is None: diversities = ["High", "Low"]
        if topologies is None: topologies = ["All High", "All Low", "Mixed", "Link-Low", "User-Low"]
        
        topics = [
            {"name": "Aroma Candle", "prompt": "Develop a catchphrase for a new Aroma Candle. Target: B2B Salons vs B2C Individuals."},
            {"name": "IT Project", "prompt": "Decide on IT Project priorities: Quality vs Cost vs Speed. We are behind schedule."}
        ]
        
        print(f"Starting Experiment...")
        
        for n in n_values:
            for topic in topics:
                for diversity in diversities:
                    for topology in topologies:
                        for trial in range(trials_per_setting):
                            print(f"\n--- Running: N={n}, Topic={topic['name']}, Div={diversity}, Topo={topology}, Trial={trial} ---")
                            
                            # 1. Setup Agents
                            agent_names = [f"Agent_{chr(65+i)}" for i in range(n)]
                            profiles = self._assign_personalities(diversity, n)
                            trust_maps = self._create_trust_graph(topology, agent_names)
                            
                            # Calculate Network Metrics
                            network_metrics = self._calculate_network_metrics(trust_maps, agent_names)
                            
                            agents = []
                            for i, name in enumerate(agent_names):
                            agents.append(CognitiveAgent(
                                    name=name,
                                    role="Member", # Simplified role, personality drives behavior
                                    big_five=profiles[i],
                                    trust_map=trust_maps[name],
                                model=model_name,
                                llm_options=llm_options
                                ))
                            
                            # 2. Run Simulation
                            if use_phased:
                                rt = PhasedRoundTable(
                                    topic['prompt'], 
                                    agents, 
                                    task_type="general",
                                    enable_observer=enable_observer,
                                    intervention_threshold=intervention_threshold, # 自律モデルのため介入しない (Observerは計測のみ)
                                    max_turns=max_turns,
                                    min_turns_per_phase=min_turns_per_phase,
                                    llm_options=llm_options,
                                    parallel_agents=parallel_agents,
                                    observer_mode=observer_mode
                                )
                            else:
                                rt = RoundTable(
                                    topic['prompt'],
                                    agents,
                                    task_type="general",
                                    max_turns=max_turns,
                                    llm_options=llm_options,
                                    parallel_agents=parallel_agents
                                )
                            history = rt.run_simulation()
                            
                            # 3. Analyze
                            analyzed_history, total_strain = self.observer.analyze_history(history)
                            # PhasedRoundTableの場合はそのプロパティを使用
                            if isinstance(rt, PhasedRoundTable):
                                consensus_reached = rt.consensus_reached
                                consensus_turns = rt.consensus_turn if consensus_reached else 100
                            else:
                                # 古いRoundTable用のフォールバック
                                consensus_turns = len(history) // n if history else 0
                            if not rt.check_consensus(rt.history[-n:]): # Check if it ended in consensus
                                consensus_turns = 100 # Penalty for no consensus
                            
                            # 4. Record
                            result = {
                                "n": n,
                                "topic": topic['name'],
                                "diversity": diversity,
                                "topology": topology,
                                "network_metrics": network_metrics,
                                "trial": trial,
                                "consensus_turns": consensus_turns,
                                "total_strain": total_strain,
                                "history": analyzed_history,
                                "use_phased": use_phased
                            }
                            
                            # PhasedRoundTable の場合、追加情報を記録
                            if use_phased and isinstance(rt, PhasedRoundTable):
                                result["final_phase"] = rt.current_phase
                                result["phase_transitions"] = rt.phase_history
                                if rt.observer:
                                    observer_summary = rt.observer.get_intervention_summary()
                                    result["interventions"] = observer_summary['total_interventions']
                                    result["intervention_history"] = observer_summary['history']
                            results.append(result)
                            self._save_results(results)
                            
        return results

    def _save_results(self, results):
        filepath = os.path.join(self.output_dir, "experiment_results.json")
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {len(results)} records to {filepath}")
