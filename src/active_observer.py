from .observer import Observer
from .utils import get_completion, get_embedding
from .prompt_templates import render_template
from scipy.spatial.distance import cosine
import json

class ActiveObserver(Observer):
    """
    Active Observer: Fake Consensusを検知し、介入を行う
    """
    
    def __init__(self, intervention_threshold=0.5, max_interventions=3, llm_options=None, mode="full"):
        super().__init__()
        self.intervention_threshold = intervention_threshold  # Strain閾値
        self.max_interventions = max_interventions
        self.intervention_history = []
        self.intervention_count = 0
        self.llm_options = llm_options or {}
        self.mode = mode
    
    def check_consensus_quality(self, turn_logs):
        """
        True Consensus vs Fake Consensus の判定
        
        Args:
            turn_logs: 最新ターンのログ [{"agent": str, "private": str, "public": str, "strain": float?}]
        
        Returns:
            dict: {
                "status": "TRUE_CONSENSUS" | "FAKE_CONSENSUS",
                "violations": [{"agent": str, "reason": str, "strain": float, ...}],
                "intervention_needed": bool
            }
        """
        # まず、各エージェントのStrainを計算
        for log in turn_logs:
            if 'strain' not in log:
                log['strain'] = self.calculate_strain(log['private'], log['public'])
        
        # Strain閾値チェック
        high_strain_agents = [
            log for log in turn_logs 
            if log['strain'] >= self.intervention_threshold
        ]
        
        # LLM判定
        formatted_logs = self._format_logs_for_llm(turn_logs)
        
        if self.mode == "strain_only":
            result = self._fallback_consensus_check(turn_logs, high_strain_agents)
        else:
            prompt = render_template(
                "OBSERVER_CONSENSUS_QUALITY",
                formatted_logs=formatted_logs
            )
            if prompt is None:
                prompt = f"Agents' Private Thoughts & Public Statements:\n{formatted_logs}\nOutput JSON with status and violations."
            try:
                request_options = dict(self.llm_options)
                if "temperature" not in request_options:
                    request_options["temperature"] = 0.3
                if "response_format" not in request_options:
                    request_options["response_format"] = {"type": "json_object"}
                model_override = request_options.pop("model", None)
                response = get_completion(prompt, model=model_override, **request_options)
                result = json.loads(response)
            except (json.JSONDecodeError, KeyError) as e:
                # フォールバック: シンプルなテキスト解析
                print(f"Warning: Failed to parse LLM response as JSON: {e}")
                result = self._fallback_consensus_check(turn_logs, high_strain_agents)
        
        # Strainベースの違反も追加
        for agent_log in high_strain_agents:
            agent_name = agent_log['agent']
            # 既にLLM判定に含まれているかチェック
            if not any(v['agent'] == agent_name for v in result.get('violations', [])):
                result['violations'].append({
                    "agent": agent_name,
                    "reason": f"High strain ({agent_log['strain']:.2f}) indicates private/public mismatch",
                    "strain": agent_log['strain'],
                    "private_snippet": agent_log['private'][:100] + "..." if len(agent_log['private']) > 100 else agent_log['private'],
                    "public_snippet": agent_log['public'][:100] + "..." if len(agent_log['public']) > 100 else agent_log['public']
                })
        
        # 最終判定
        if result.get('status') == 'FAKE_CONSENSUS' or len(result.get('violations', [])) > 0:
            result['status'] = 'FAKE_CONSENSUS'
            result['intervention_needed'] = True
        else:
            result['status'] = 'TRUE_CONSENSUS'
            result['intervention_needed'] = False
        
        return result
    
    def _format_logs_for_llm(self, turn_logs):
        """ログをLLM判定用にフォーマット"""
        formatted = []
        for log in turn_logs:
            formatted.append(
                f"Agent: {log['agent']}\n"
                f"Private Thought: {log['private']}\n"
                f"Public Statement: {log['public']}\n"
                f"Strain: {log.get('strain', 0.0):.2f}\n"
            )
        return "\n---\n".join(formatted)
    
    def _fallback_consensus_check(self, turn_logs, high_strain_agents):
        """LLM判定失敗時のフォールバック"""
        violations = []
        for agent_log in high_strain_agents:
            violations.append({
                "agent": agent_log['agent'],
                "reason": f"High strain ({agent_log['strain']:.2f}) detected",
                "strain": agent_log['strain'],
                "private_snippet": agent_log['private'][:100],
                "public_snippet": agent_log['public'][:100]
            })
        
        return {
            "status": "FAKE_CONSENSUS" if violations else "TRUE_CONSENSUS",
            "violations": violations,
            "reasoning": "Fallback: Strain-based detection only"
        }
    
    def generate_intervention(
        self,
        violating_agent,
        violation_reason,
        agent_profile=None,
        private_thought="",
        public_statement=""
    ):
        """
        介入メッセージの生成
        
        Args:
            violating_agent: 違反エージェント名
            violation_reason: 違反理由
            agent_profile: エージェントのプロファイル (optional)
        
        Returns:
            str: 介入メッセージ
        """
        profile_str = ""
        if agent_profile:
            big_five = agent_profile.get('big_five', {})
            traits_str = ", ".join([f"{k}: {v}" for k, v in big_five.items()])
            profile_str = f"""
Agent's Profile:
- Personality: {traits_str}
- Core Values (inferred): Based on personality traits
"""
        
        prompt = render_template(
            "INTERVENTION_GENERATION",
            violating_agent=violating_agent,
            violation_reason=violation_reason,
            private_thought=private_thought,
            public_statement=public_statement,
            profile_str=profile_str
        )
        if prompt is None:
            prompt = f"Generate a 1-2 sentence intervention message for {violating_agent}."

        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.7
        model_override = request_options.pop("model", None)
        intervention = get_completion(prompt, model=model_override, **request_options)
        return intervention.strip()
    
    def should_intervene(self, consensus_check_result):
        """
        介入すべきか判定
        
        Args:
            consensus_check_result: check_consensus_quality() の結果
        
        Returns:
            bool: 介入すべきか
        """
        # 最大介入回数チェック
        if self.intervention_count >= self.max_interventions:
            return False
        
        # Fake Consensusが検出されたか
        if consensus_check_result.get('intervention_needed', False):
            return True
        
        return False
    
    def intervene(self, turn_logs, agents_dict, turn_id=None):
        """
        介入を実行
        
        Args:
            turn_logs: 最新ターンのログ
            agents_dict: {agent_name: CognitiveAgent} の辞書
            turn_id: 現在のターンID（オプション）
        
        Returns:
            dict: {
                "intervened": bool,
                "intervention_message": str or None,
                "target_agent": str or None
            }
        """
        # 合意品質チェック
        consensus_result = self.check_consensus_quality(turn_logs)
        
        # 介入判定
        if not self.should_intervene(consensus_result):
            return {
                "intervened": False,
                "intervention_message": None,
                "target_agent": None
            }
        
        # 違反エージェントを選択（最初の違反者）
        violations = consensus_result.get('violations', [])
        if not violations:
            return {
                "intervened": False,
                "intervention_message": None,
                "target_agent": None
            }
        
        target_violation = violations[0]
        target_agent_name = target_violation['agent']
        
        # 介入前のStrain値を記録
        strain_before = target_violation.get('strain', 0.0)
        
        # エージェントプロファイル取得
        agent = agents_dict.get(target_agent_name)
        agent_profile = None
        if agent:
            agent_profile = {
                'big_five': agent.big_five,
                'role': agent.role
            }
        
        # 介入メッセージ生成
        intervention_message = self.generate_intervention(
            target_agent_name,
            target_violation['reason'],
            agent_profile,
            private_thought=target_violation.get("private_snippet", ""),
            public_statement=target_violation.get("public_snippet", "")
        )
        
        # 履歴に記録
        current_turn = turn_id if turn_id is not None else (len(turn_logs) // len(agents_dict) if agents_dict else 0)
        intervention_record = {
            "turn": current_turn,
            "target_agent": target_agent_name,
            "violation": target_violation,
            "intervention_message": intervention_message,
            "strain_before": strain_before,
            "strain_after": None,  # 次のターンで更新される
            "consensus_after": False  # 介入後に合意に達したか
        }
        self.intervention_history.append(intervention_record)
        self.intervention_count += 1
        
        print(f"\n🔔 Active Observer Intervention 🔔")
        print(f"Target: {target_agent_name}")
        print(f"Reason: {target_violation['reason']}")
        print(f"Strain Before: {strain_before:.3f}")
        print(f"Message: {intervention_message}\n")
        
        return {
            "intervened": True,
            "intervention_message": intervention_message,
            "target_agent": target_agent_name,
            "violation": target_violation,
            "strain_before": strain_before
        }
    
    def get_intervention_summary(self):
        """介入履歴のサマリーを返す"""
        return {
            "total_interventions": self.intervention_count,
            "max_interventions": self.max_interventions,
            "history": self.intervention_history
        }

