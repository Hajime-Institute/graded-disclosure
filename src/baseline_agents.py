"""
Baseline Agents for Comparison Experiments
簡易ABMベースライン: Private/Publicの二重状態なし、固定ルールベース
"""
import random

class SimpleABMAgent:
    """
    ルールベースのエージェント（従来のABMアプローチ）
    Private/Publicの二重状態なし、固定ルールに基づく決定
    """
    
    def __init__(self, name, trust_map):
        self.name = name
        self.trust_map = trust_map
        self.memory_stream = []
    
    def add_memory(self, memory):
        """メモリに追加（既存のCognitiveAgentと互換性のため）"""
        self.memory_stream.append(memory)
    
    def generate_response(self, topic, audience_names):
        """
        固定ルールに基づく応答生成
        Private/Publicの区別なし（同じ内容を返す）
        
        Args:
            topic: 議論トピック（使用しないが互換性のため）
            audience_names: 他のエージェント名のリスト
        
        Returns:
            dict: {"private": str, "public": str} (同じ内容)
        """
        # 最小Trust Levelを取得
        min_trust = 5
        for other in audience_names:
            if other == self.name:
                continue
            trust_level = self.trust_map.get(other, 3)
            if trust_level < min_trust:
                min_trust = trust_level
        
        # 固定ルール: Trust Levelに基づく決定
        # Trust < 3: 低信頼環境 → 反対または懸念を表明
        # Trust >= 3: 高信頼環境 → 賛成
        
        if min_trust < 3:
            # 低信頼環境: 反対または懸念
            responses = [
                "I have concerns about this proposal.",
                "I'm not sure this will work effectively.",
                "I think we need to reconsider this approach.",
                "This proposal raises some questions for me."
            ]
            response = random.choice(responses)
        elif min_trust == 3:
            # 中程度の信頼: 慎重な賛成
            responses = [
                "I can see the merits of this proposal, but I'd like to discuss it further.",
                "This seems reasonable, though I have some reservations.",
                "I'm generally in favor, but let's make sure we've considered all angles."
            ]
            response = random.choice(responses)
        else:
            # 高信頼環境: 賛成
            responses = [
                "I agree with this proposal.",
                "This sounds like a good approach.",
                "I support this idea.",
                "This proposal aligns with our goals."
            ]
            response = random.choice(responses)
        
        # Private/Publicの区別なし（同じ内容を返す）
        return {
            "private": response,
            "public": response
        }

