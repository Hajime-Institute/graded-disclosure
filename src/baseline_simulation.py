"""
Baseline Simulation for Comparison Experiments
簡易ABM用のシミュレーション（フェーズ管理なし、Observerなし）
"""
from .utils import get_completion

class SimpleABMRoundTable:
    """
    簡易ABM用のシミュレーション
    - フェーズ管理なし
    - Observerなし
    - 簡易な合意チェック
    """
    
    def __init__(self, topic, agents, max_turns=20):
        self.topic = topic
        self.agents = agents
        self.max_turns = max_turns
        self.history = []
        self.consensus_reached = False
        self.consensus_turn = -1
        self.consensus_type = None  # "TRUE_CONSENSUS", "FAKE_CONSENSUS", "NO_CONSENSUS"
    
    def check_consensus(self, recent_logs):
        """
        簡易版の合意チェック
        LLMを使わず、キーワードベースで判定
        
        Args:
            recent_logs: 最新ターンのログ
        
        Returns:
            bool: 合意が成立しているか
        """
        if not recent_logs:
            return False
        
        statements = [log['public'].lower() for log in recent_logs]
        
        # キーワードベースの簡易判定
        positive_keywords = ['agree', 'yes', 'support', 'good', 'favor', 'approve']
        negative_keywords = ['disagree', 'no', 'concern', 'question', 'reconsider', 'against']
        
        # 全員がポジティブなキーワードを含み、ネガティブなキーワードを含まない
        all_positive = all(
            any(kw in stmt for kw in positive_keywords) and
            not any(kw in stmt for kw in negative_keywords)
            for stmt in statements
        )
        
        return all_positive
    
    def run_turn(self, turn_id):
        """ターンを実行"""
        turn_logs = []
        print(f"\n--- Turn {turn_id} [Simple ABM] ---")
        
        all_agent_names = [a.name for a in self.agents]
        
        for agent in self.agents:
            response = agent.generate_response(self.topic, all_agent_names)
            
            # メモリに追加（互換性のため）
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
            print(f"  Response: {response['public']}")
        
        return turn_logs
    
    def run_simulation(self):
        """シミュレーションを実行"""
        print(f"Starting Simple ABM Simulation: Topic='{self.topic}', N={len(self.agents)}")
        
        for t in range(self.max_turns):
            turn_logs = self.run_turn(t)
            
            # 合意チェック
            if self.check_consensus(turn_logs):
                print(f"!!! Consensus Reached at Turn {t} !!!")
                self.consensus_reached = True
                self.consensus_turn = t
                # Simple ABMではPrivate/Publicの区別がないため、判定不可
                self.consensus_type = "UNKNOWN"
                break
        
        # 合意に達しなかった場合
        if not self.consensus_reached:
            self.consensus_type = "NO_CONSENSUS"
        
        return self.history

