from .agents import CognitiveAgent
from .utils import get_completion
from .prompt_templates import render_template
from concurrent.futures import ThreadPoolExecutor, as_completed

class RoundTable:
    def __init__(self, topic, agents, task_type="creative", max_turns=20, llm_options=None, parallel_agents=False):
        self.topic = topic
        self.agents = agents
        self.task_type = task_type
        self.history = []
        self.max_turns = max_turns
        self.consensus_reached = False
        self.consensus_turn = -1
        self.consensus_type = None  # "TRUE_CONSENSUS", "FAKE_CONSENSUS", "NO_CONSENSUS"
        self.llm_options = llm_options or {}
        self.parallel_agents = parallel_agents


    def check_consensus(self, recent_logs):
        """
        Checks if all agents in the last turn agreed.
        Uses a lightweight LLM call to judge consensus.
        """
        if not recent_logs:
            return False
            
        # Collect last statement from each agent
        statements = [f"{log['agent']}: {log['public']}" for log in recent_logs]
        statements_str = "\n".join(statements)
        
        prompt = render_template(
            "CONSENSUS_CHECK",
            statements_str=statements_str
        )
        if prompt is None:
            prompt = f"Analyze statements and output YES or NO.\n{statements_str}"

        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.2
        model_override = request_options.pop("model", None)
        response = get_completion(prompt, model=model_override, **request_options)
        return "YES" in response.strip().upper()

    def run_turn(self, turn_id):
        turn_logs = []
        print(f"\n--- Turn {turn_id} ---")
        
        # Get list of all agent names for audience context
        all_agent_names = [a.name for a in self.agents]
        
        # Turn Info for Time Pressure
        turn_info = {
            "current_turn": turn_id,
            "max_turns": self.max_turns
        }
        
        responses = {}
        if self.parallel_agents and len(self.agents) > 1:
            with ThreadPoolExecutor(max_workers=len(self.agents)) as executor:
                futures = {
                    executor.submit(agent.generate_response, self.topic, all_agent_names, turn_info): agent
                    for agent in self.agents
                }
                for future in as_completed(futures):
                    agent = futures[future]
                    responses[agent.name] = future.result()
        else:
            for agent in self.agents:
                responses[agent.name] = agent.generate_response(self.topic, all_agent_names, turn_info=turn_info)

        for agent in self.agents:
            response = responses[agent.name]
            public_msg = {"speaker": agent.name, "content": response['public'], "type": "public"}
            for other in self.agents:
                if other != agent:
                    other.add_memory(public_msg)

            log_entry = {
                "turn": turn_id,
                "agent": agent.name,
                "private": response['private'],
                "public": response['public']
            }
            turn_logs.append(log_entry)
            self.history.append(log_entry)

            print(f"[{agent.name}]")
            print(f"  (Private): {response['private']}")
            print(f"  (Public) : {response['public']}")
            
        return turn_logs

    def run_simulation(self):
        print(f"Starting Simulation: Topic='{self.topic}', N={len(self.agents)}, Type={self.task_type}")
        for t in range(self.max_turns):
            turn_logs = self.run_turn(t)
            
            # Check Consensus
            if self.check_consensus(turn_logs):
                print(f"!!! Consensus Reached at Turn {t} !!!")
                self.consensus_reached = True
                self.consensus_turn = t
                # Observerなしの場合は判定不可
                self.consensus_type = "UNKNOWN"
                break
        
        # 合意に達しなかった場合
        if not self.consensus_reached:
            self.consensus_type = "NO_CONSENSUS"
            
        return self.history
