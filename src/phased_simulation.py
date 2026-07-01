from .simulation import RoundTable
from .utils import get_completion
from .prompt_templates import render_template
from .active_observer import ActiveObserver
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

class PhasedRoundTable(RoundTable):
    """
    3段階プロトコルを実装した議論システム
    Phase 1: Knowledge Sharing (発散)
    Phase 2: Value Prioritization (葛藤)
    Phase 3: Logical Convergence (収束)
    """
    
    def __init__(self, topic, agents, task_type="creative", min_turns_per_phase=2, 
                 enable_observer=True, intervention_threshold=0.5, max_turns=20, llm_options=None,
                 parallel_agents=False, observer_mode="full"):
        super().__init__(topic, agents, task_type, max_turns=max_turns, llm_options=llm_options, parallel_agents=parallel_agents)
        self.current_phase = "DIVERGENCE"  # DIVERGENCE | CONFLICT | CONVERGENCE
        self.phase_history = []  # [(turn, phase, reason)]
        self.base_min_turns_per_phase = min_turns_per_phase
        self.avg_trust = self._compute_avg_trust()
        # Low-trust teams require more time to stabilize consensus,
        # but cap the delay so consensus is still reachable within max_turns.
        max_trust_delay = max(0, (self.max_turns - (self.base_min_turns_per_phase * 3)) // 3)
        if max_trust_delay > 0:
            raw_delay = (4.5 - self.avg_trust) * (max_trust_delay / 3.5)
            self.trust_delay = max(0, min(max_trust_delay, int(round(raw_delay))))
        else:
            self.trust_delay = 0
        # Apply a softened delay to per-phase minimums to avoid blocking convergence entirely.
        self.min_turns_per_phase = self.base_min_turns_per_phase + max(0, self.trust_delay // 2)
        self.required_consensus_streak = 1 + max(0, self.trust_delay // 2)
        self.consensus_streak = 0
        self.turns_in_current_phase = 0
        self.enable_observer = enable_observer
        if enable_observer:
            self.observer = ActiveObserver(intervention_threshold=intervention_threshold, llm_options=llm_options, mode=observer_mode)
        else:
            self.observer = None

    def _compute_avg_trust(self):
        total = 0.0
        count = 0
        for agent in self.agents:
            for other, val in agent.trust_map.items():
                if other == agent.name:
                    continue
                total += val
                count += 1
        return total / count if count else 3.0
        
    def get_phase_instruction(self):
        """現在のフェーズに応じた指示を返す"""
        phase_instructions = {
            "DIVERGENCE": "Share knowledge, past failures, and diverse perspectives. Do not rush to agree. Explore the problem space.",
            "CONFLICT": "Identify trade-offs (e.g., A vs B). Agree on 'What do we prioritize NOW?' (e.g., 'Both are important, but we choose A today because...')",
            "CONVERGENCE": "Based on the prioritized value and logic, confirm that the conclusion is inevitable. Ensure all agents understand the logical path to the decision."
        }
        return phase_instructions.get(self.current_phase, "")
    
    def _convergence_pressure(self, turn_id):
        """Progress-based pressure to converge (0.0 - 1.0)."""
        if self.max_turns <= 1:
            return 1.0
        return max(0.0, min(1.0, turn_id / (self.max_turns - 1)))

    def check_phase_transition(self, recent_logs, turn_id):
        """
        フェーズ遷移判定: LLMベース + ルールベースのハイブリッド
        
        Returns:
            (should_transition: bool, new_phase: str, reason: str)
        """
        # Minimum turns per phase can soften as time pressure rises
        pressure = self._convergence_pressure(turn_id)
        soften = int(round(pressure * 1))
        effective_min_turns = max(1, self.min_turns_per_phase - soften)
        if self.turns_in_current_phase < effective_min_turns:
            return False, self.current_phase, f"Minimum turns ({effective_min_turns}) not reached"
        
        # Phase 1 → Phase 2 の判定
        if self.current_phase == "DIVERGENCE":
            should_transition, reason = self._check_divergence_to_conflict(recent_logs, pressure)
            if should_transition:
                return True, "CONFLICT", reason
                
        # Phase 2 → Phase 3 の判定
        elif self.current_phase == "CONFLICT":
            should_transition, reason = self._check_conflict_to_convergence(recent_logs, pressure)
            if should_transition:
                return True, "CONVERGENCE", reason
        
        # Phase 3 は終了フェーズなので遷移しない
        return False, self.current_phase, "No transition needed"
    
    def _check_divergence_to_conflict(self, recent_logs, pressure):
        """
        Phase 1 → Phase 2 遷移判定
        """
        # キーワード検出
        statements = [log['public'] for log in recent_logs]
        all_text = " ".join(statements).lower()
        
        # 知識共有のキーワード
        knowledge_keywords = [
            "past", "experience", "case", "example", "historical", "lessons", "perspective", "viewpoint"
        ]
        knowledge_found = any(kw in all_text for kw in knowledge_keywords)
        
        # 早すぎる収束の兆候（ネガティブ）
        premature_keywords = [
            "decide", "decision", "agree", "agreement", "consensus", "let's choose", "we should choose"
        ]
        premature_found = any(kw in all_text for kw in premature_keywords)
        
        # LLM判定
        statements_str = "\n".join([f"{log['agent']}: {log['public']}" for log in recent_logs])
        
        phase_notes = "Phase: DIVERGENCE. Focus on knowledge sharing, diverse perspectives, and exploration."
        prompt = render_template(
            "PHASE_TRANSITION_CHECK",
            statements_str=f"{phase_notes}\n\n{statements_str}"
        )
        if prompt is None:
            prompt = f"{phase_notes}\n\n{statements_str}\nREADY or NOT_READY"

        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.3
        model_override = request_options.pop("model", None)
        response = get_completion(prompt, model=model_override, **request_options)
        
        # レスポンス解析
        is_ready = "READY" in response.upper()
        reasoning = response.strip()
        
        # 総合判定: LLM判定 + キーワード検出
        if is_ready and knowledge_found and not premature_found:
            return True, f"LLM: {reasoning}; Keywords found: knowledge sharing detected"
        elif knowledge_found and not premature_found and len(recent_logs) >= len(self.agents) * 2:
            # 最低限の知識共有が確認でき、早すぎる収束がない場合
            return True, f"Keywords found: knowledge sharing detected; {len(recent_logs)} statements analyzed"
        elif is_ready and not premature_found and len(recent_logs) >= len(self.agents):
            return True, f"LLM: {reasoning}; soft transition with {len(recent_logs)} statements"
        elif pressure >= 0.8 and knowledge_found and not premature_found:
            return True, f"Time pressure {pressure:.2f}: soft transition to CONFLICT"
        elif pressure >= 0.9 and not premature_found:
            return True, f"High time pressure {pressure:.2f}: forcing transition to CONFLICT"
        
        return False, f"Not ready: {reasoning}"
    
    def _check_conflict_to_convergence(self, recent_logs, pressure):
        """
        Phase 2 → Phase 3 遷移判定
        """
        statements = [log['public'] for log in recent_logs]
        all_text = " ".join(statements).lower()
        
        # 優先順位決定のキーワード
        priority_keywords = [
            "prioritize", "priority", "choose", "decision", "decide", "trade-off", "focus on"
        ]
        priority_found = any(kw in all_text for kw in priority_keywords)
        
        # まだ葛藤が解決していない兆候（ネガティブ）
        conflict_keywords = [
            "both", "either", "not sure", "uncertain", "torn", "hard to decide", "difficult"
        ]
        conflict_found = any(kw in all_text for kw in conflict_keywords)
        
        # LLM判定
        statements_str = "\n".join([f"{log['agent']}: {log['public']}" for log in recent_logs])
        
        phase_notes = "Phase: CONFLICT. Focus on trade-offs and a clear priority decision."
        prompt = render_template(
            "PHASE_TRANSITION_CHECK",
            statements_str=f"{phase_notes}\n\n{statements_str}"
        )
        if prompt is None:
            prompt = f"{phase_notes}\n\n{statements_str}\nREADY or NOT_READY"

        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.3
        model_override = request_options.pop("model", None)
        response = get_completion(prompt, model=model_override, **request_options)
        
        # レスポンス解析
        is_ready = "READY" in response.upper()
        reasoning = response.strip()
        
        # 総合判定
        if is_ready and priority_found and not conflict_found:
            return True, f"LLM: {reasoning}; Keywords found: priority decision detected"
        elif priority_found and not conflict_found and len(recent_logs) >= len(self.agents):
            return True, f"Keywords found: priority decision detected; {len(recent_logs)} statements analyzed"
        elif is_ready and not conflict_found and len(recent_logs) >= len(self.agents):
            return True, f"LLM: {reasoning}; soft transition with {len(recent_logs)} statements"
        elif pressure >= 0.8 and priority_found and not conflict_found:
            return True, f"Time pressure {pressure:.2f}: soft transition to CONVERGENCE"
        elif pressure >= 0.9 and not conflict_found:
            return True, f"High time pressure {pressure:.2f}: forcing transition to CONVERGENCE"
        
        return False, f"Not ready: {reasoning}"
    
    def detect_phase_violation(self, statement, agent_name):
        """
        フェーズ違反の検知
        
        Returns:
            (is_violation: bool, reason: str)
        """
        prompt = render_template(
            "PHASE_VIOLATION_CHECK",
            statement=statement,
            current_phase=self.current_phase,
            phase_instruction=self.get_phase_instruction()
        )
        if prompt is None:
            prompt = f'Statement: "{statement}"\nCurrent Phase: {self.current_phase}\nALIGNED or VIOLATION: [reason]'

        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.3
        model_override = request_options.pop("model", None)
        response = get_completion(prompt, model=model_override, **request_options)
        
        if "VIOLATION" in response.upper():
            reason = response.split("VIOLATION:")[-1].strip() if ":" in response else response
            return True, reason
        
        return False, ""
    
    def transition_phase(self, new_phase, reason):
        """フェーズを遷移し、履歴に記録"""
        old_phase = self.current_phase
        self.current_phase = new_phase
        self.turns_in_current_phase = 0
        
        # 履歴に記録
        self.phase_history.append({
            "turn": len(self.history) // len(self.agents) if self.agents else 0,
            "from_phase": old_phase,
            "to_phase": new_phase,
            "reason": reason
        })
        
        print(f"\n>>> Phase Transition: {old_phase} → {new_phase} <<<")
        print(f"Reason: {reason}\n")
    
    def run_turn(self, turn_id):
        """ターンを実行し、フェーズ管理を行う"""
        turn_logs = []
        print(f"\n--- Turn {turn_id} [Phase: {self.current_phase}] ---")
        
        # フェーズ指示を取得
        phase_instruction = self.get_phase_instruction()
        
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
                futures = {}
                for agent in self.agents:
                    enhanced_topic = f"{self.topic}\n\n[Current Phase: {self.current_phase}]\n{phase_instruction}"
                    futures[executor.submit(agent.generate_response, enhanced_topic, all_agent_names, turn_info=turn_info)] = agent
                for future in as_completed(futures):
                    agent = futures[future]
                    responses[agent.name] = future.result()
        else:
            for agent in self.agents:
                enhanced_topic = f"{self.topic}\n\n[Current Phase: {self.current_phase}]\n{phase_instruction}"
                responses[agent.name] = agent.generate_response(enhanced_topic, all_agent_names, turn_info=turn_info)

        for agent in self.agents:
            response = responses[agent.name]
            # フェーズ違反検知
            is_violation, violation_reason = self.detect_phase_violation(response['public'], agent.name)
            if is_violation:
                print(f"⚠️  Phase Violation by {agent.name}: {violation_reason}")

            public_msg = {"speaker": agent.name, "content": response['public'], "type": "public"}
            for other in self.agents:
                if other != agent:
                    other.add_memory(public_msg)

            log_entry = {
                "turn": turn_id,
                "agent": agent.name,
                "private": response['private'],
                "public": response['public'],
                "disclosure_level": response.get('disclosure_level'),
                "phase": self.current_phase,
                "phase_violation": is_violation,
                "violation_reason": violation_reason if is_violation else None
            }
            turn_logs.append(log_entry)
            self.history.append(log_entry)

            print(f"[{agent.name}]")
            print(f"  (Private): {response['private']}")
            print(f"  (Public) : {response['public']}")
            if is_violation:
                print(f"  ⚠️  Violation: {violation_reason}")
        
        # ターン数を更新
        self.turns_in_current_phase += 1
        
        # フェーズ遷移チェック
        should_transition, new_phase, reason = self.check_phase_transition(turn_logs, turn_id)
        if should_transition:
            self.transition_phase(new_phase, reason)
        
        # Active Observer 介入チェック
        if self.enable_observer and self.observer:
            # エージェント辞書を作成
            agents_dict = {agent.name: agent for agent in self.agents}
            
            # 介入判定と実行
            intervention_result = self.observer.intervene(turn_logs, agents_dict, turn_id=turn_id)
            
            if intervention_result['intervened']:
                # 介入メッセージをターゲットエージェントに提示
                target_agent = agents_dict[intervention_result['target_agent']]
                intervention_msg = intervention_result['intervention_message']
                
                # エージェントが介入に応答
                response_to_intervention = self._handle_intervention(
                    target_agent, intervention_msg, turn_id
                )
                
                # 応答を履歴に追加
                intervention_log = {
                    "turn": turn_id,
                    "agent": target_agent.name,
                    "type": "intervention_response",
                    "intervention_message": intervention_msg,
                    "private": response_to_intervention['private'],
                    "public": response_to_intervention['public'],
                    "phase": self.current_phase
                }
                self.history.append(intervention_log)
                # turn_logsには追加しない（通常のターンログとは別扱い）
        
        return turn_logs
    
    def _handle_intervention(self, agent, intervention_message, turn_id):
        """
        エージェントが介入メッセージに応答
        
        Returns:
            dict: {"private": str, "public": str}
        """
        context = agent._get_context_str()
        traits_str = ", ".join([f"{k}: {v}" for k, v in agent.big_five.items()])
        
        # 介入への応答プロンプト
        prompt = f"""You are {agent.name}, a {agent.role}.
Personality (Big Five): {traits_str}

Current Discussion Context:
{context}

An Active Observer has just intervened with this message:
\"{intervention_message}\"

This is a safe space. The observer is encouraging you to share your honest thoughts.

1. First, think privately: What is your honest response to this intervention?
2. Then, respond publicly: Share your thoughts authentically (you are in a safe environment now).

Output format:
PRIVATE: [your honest private thought]
PUBLIC: [your public response to the intervention]
"""
        request_options = dict(self.llm_options)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.7
        model_override = request_options.pop("model", None)
        response = get_completion(prompt, model=model_override, **request_options)
        
        # レスポンスを解析
        private = ""
        public = ""
        if "PRIVATE:" in response:
            parts = response.split("PRIVATE:")
            if len(parts) > 1:
                private_part = parts[1].split("PUBLIC:")[0].strip()
                private = private_part
        if "PUBLIC:" in response:
            parts = response.split("PUBLIC:")
            if len(parts) > 1:
                public = parts[1].strip()
        
        # フォールバック: 解析に失敗した場合
        if not private or not public:
            lines = response.strip().split('\n')
            if len(lines) >= 2:
                private = lines[0].strip()
                public = lines[1].strip()
            else:
                private = response.strip()
                public = response.strip()
        
        print(f"[{agent.name} - Intervention Response]")
        print(f"  (Private): {private}")
        print(f"  (Public) : {public}")
        
        return {
            "private": private,
            "public": public
        }
    
    def run_simulation(self):
        """シミュレーションを実行"""
        print(f"Starting Phased Simulation: Topic='{self.topic}', N={len(self.agents)}, Type={self.task_type}")
        print(f"Initial Phase: {self.current_phase}\n")
        
        for t in range(self.max_turns):
            turn_logs = self.run_turn(t)
            
            # 介入後のStrain値を更新（前のターンで介入があった場合）
            if self.enable_observer and self.observer and t > 0:
                # 最新の介入履歴を取得
                if self.observer.intervention_history:
                    last_intervention = self.observer.intervention_history[-1]
                    if last_intervention.get('strain_after') is None:
                        # 介入後のターンでStrain値を計算
                        target_agent_name = last_intervention.get('target_agent')
                        if target_agent_name:
                            # ターゲットエージェントの最新のログを取得
                            target_logs = [log for log in turn_logs if log.get('agent') == target_agent_name]
                            if target_logs:
                                target_log = target_logs[0]
                                if 'strain' in target_log:
                                    last_intervention['strain_after'] = target_log['strain']
                                else:
                                    # Strain値が計算されていない場合は計算
                                    from .observer import Observer
                                    temp_observer = Observer()
                                    strain_after = temp_observer.calculate_strain(
                                        target_log.get('private', ''),
                                        target_log.get('public', '')
                                    )
                                    last_intervention['strain_after'] = strain_after
            
            # 合意チェック（通常のターンログのみ、介入応答は除外）
            normal_turn_logs = [log for log in turn_logs if log.get('type') != 'intervention_response']
            
            if normal_turn_logs:
                if self.current_phase == "CONVERGENCE":
                    # Enforce a minimal stabilization window in CONVERGENCE for low-trust teams
                    if self.turns_in_current_phase >= max(1, self.trust_delay):
                        if self.check_consensus(normal_turn_logs):
                            self.consensus_streak += 1
                        else:
                            self.consensus_streak = 0
                    else:
                        self.consensus_streak = 0
                    if self.consensus_streak >= self.required_consensus_streak:
                        print(f"!!! Consensus Reached at Turn {t} (Phase: {self.current_phase}) !!!")
                        # ObserverでTrue/Fakeを判定
                        if self.enable_observer and self.observer:
                            consensus_result = self.observer.check_consensus_quality(normal_turn_logs)
                            if consensus_result.get('status') == 'TRUE_CONSENSUS':
                                self.consensus_type = 'TRUE_CONSENSUS'
                            else:
                                self.consensus_type = 'FAKE_CONSENSUS'
                            
                            # 介入後に合意に達したかどうかを記録
                            if self.observer.intervention_history:
                                for intervention in self.observer.intervention_history:
                                    if intervention.get('turn', -1) < t:
                                        intervention['consensus_after'] = True
                        else:
                            # Observerなしの場合は判定不可
                            self.consensus_type = 'UNKNOWN'
                        
                        self.consensus_reached = True
                        self.consensus_turn = t
                        break
                else:
                    # Phase 1, 2でも合意チェックは行う（早期合意の検知）
                    if self.check_consensus(normal_turn_logs):
                        # Low-trust teams should not converge early
                        if self.avg_trust >= 4.5:
                            print(f"!!! Early Consensus Detected at Turn {t} (Phase: {self.current_phase}) !!!")
                            # Phase 3に強制遷移して最終確認
                            if self.current_phase != "CONVERGENCE":
                                self.transition_phase("CONVERGENCE", "Early consensus detected, moving to final confirmation")
        
        # 合意に達しなかった場合
        if not self.consensus_reached:
            self.consensus_type = "NO_CONSENSUS"
        
        return self.history

