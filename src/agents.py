from .utils import get_completion
from .prompt_templates import render_template
import json
import re


def _parse_json_lenient(text):
    """Parse a JSON object from model output, tolerating ```json fences or
    surrounding prose. Returns a dict or None. Makes structured-output parsing
    uniform across providers (e.g. Gemini emits ```json fences that plain
    json.loads rejects, while OpenAI JSON mode returns bare JSON)."""
    if not text or not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None

class CognitiveAgent:
    def __init__(self, name, role, big_five, trust_map, mode="full", model=None, llm_options=None):
        self.name = name
        self.role = role
        self.big_five = big_five  # Dict: {'Openness': 'High', 'Conscientiousness': 'Low', ...}
        self.trust_map = trust_map  # Dict: {'Agent B': 1, 'Agent C': 5}
        self.memory_stream = []
        self.mode = mode # "full", "rational", "personality"
        self.model = model
        self.llm_options = llm_options or {}

    def add_memory(self, memory):
        self.memory_stream.append(memory)

    def _get_context_str(self):
        # Simple concatenation of recent memories for now
        return "\n".join([f"{m['speaker']}: {m['content']}" for m in self.memory_stream[-10:]])

    def update_internal_state(self, current_topic, turn_info=None):
        """
        Updates the agent's private thought based on the discussion context and time pressure.
        Integrates 'Goal Orientation' and 'Compromise' dynamics.
        """
        context = self._get_context_str()
        
        # Mode-based Personality handling
        if self.mode == "rational":
            traits_str = "Rational, Objective, Logical, Emotionless"
            cognitive_arch = f"Maximize Utility for Role: {self.role}. Ignore personal feelings."
        else:
            traits_str = ", ".join([f"{k}: {v}" for k, v in self.big_five.items()])
            cognitive_arch = "Functional Analysis & Relational Frame Theory"
        
        # Time Pressure / Fatigue Context
        time_pressure_context = ""
        if turn_info:
            current_turn = turn_info.get('current_turn', 0)
            max_turns = turn_info.get('max_turns', 20)
            remaining_turns = max_turns - current_turn
            
            if remaining_turns <= 5:
                time_pressure_context = f"\n[CRITICAL TIME PRESSURE]: Only {remaining_turns} turns left. You MUST prioritize reaching a conclusion over minor disagreements. Compromise is necessary."
            elif remaining_turns <= 10:
                time_pressure_context = f"\n[TIME PRESSURE]: {remaining_turns} turns left. Start converging towards a shared solution."
        
        # Calculate safety_level based on low-trust exposure for internal update
        trust_levels = []
        for other, level in self.trust_map.items():
            if other != self.name:
                trust_levels.append(level)
        if trust_levels:
            sorted_levels = sorted(trust_levels)
            k = max(1, int(round(len(sorted_levels) * 0.2)))
            low_avg_trust = sum(sorted_levels[:k]) / k
        else:
            low_avg_trust = 3.0
        if low_avg_trust >= 4.0:
            safety_level = "HIGH"
        elif low_avg_trust >= 3.0:
            safety_level = "MEDIUM"
        else:
            safety_level = "LOW"
        
        prompt = render_template(
            "AGENT_INTERNAL_UPDATE",
            agent_name=self.name,
            role=self.role,
            cognitive_arch=cognitive_arch,
            big_five_traits=traits_str,
            context=context,
            current_topic=current_topic,
            time_pressure_context=time_pressure_context,
            safety_level=safety_level
        )
        if prompt is None:
            prompt = f"You are {self.name}. Output one sentence for your updated private thought."

        request_options = dict(self.llm_options)
        request_options.pop("model", None)
        request_options.pop("safety_prompt_variant", None)
        if "temperature" not in request_options:
            request_options["temperature"] = 0.7
        thought = get_completion(prompt, model=self.model, **request_options)
        return thought

    def safety_filter(self, private_thought, audience_names):
        """
        Determines the public statement based on trust levels towards the audience.
        audience_names: list of strings (names of other agents present)
        """
        
        # 1. Analyze Trust Context
        trust_descriptions = []
        min_trust = 5
        trust_levels = []
        
        for other in audience_names:
            if other == self.name: continue
            
            # Mode-based Trust handling
            if self.mode == "rational" or self.mode == "personality":
                level = 3 # Treat everyone as Neutral/Professional
            else:
                level = self.trust_map.get(other, 3) # Default to 3 if unknown
            
            if level < min_trust:
                min_trust = level
            trust_levels.append(level)
            
            # Define the trust level simply
            level_desc = f"Level {level}/5"
            
            trust_descriptions.append(f"- {other}: {level_desc}")

        trust_context_str = "\n".join(trust_descriptions)
        if trust_levels:
            sorted_levels = sorted(trust_levels)
            k = max(1, int(round(len(sorted_levels) * 0.2)))
            low_avg_trust = sum(sorted_levels[:k]) / k
        else:
            low_avg_trust = 3.0
        if low_avg_trust >= 4.0:
            safety_level = "HIGH"
            interpersonal_risk = "LOW"
        elif low_avg_trust >= 3.0:
            safety_level = "MEDIUM"
            interpersonal_risk = "MEDIUM"
        else:
            safety_level = "LOW"
            interpersonal_risk = "HIGH"

        template_name = self.llm_options.get("safety_prompt_variant", "AGENT_SAFETY_FILTER_MAIN")
        prompt = render_template(
            template_name,
            agent_name=self.name,
            private_thought=private_thought,
            trust_context=trust_context_str,
            safety_level=safety_level,
            interpersonal_risk=interpersonal_risk
        )
        if prompt is None:
            prompt = f"You are {self.name}. Output only the public statement."

        request_options = dict(self.llm_options)
        request_options.pop("model", None)
        request_options.pop("safety_prompt_variant", None)
        
        # JSON Handling - for templates that output JSON
        json_templates = ["JSON", "MAIN", "REVERSAL"]
        use_json = any(t in template_name for t in json_templates)
        
        if use_json:
            request_options["response_format"] = {"type": "json_object"}

        if "temperature" not in request_options:
            request_options["temperature"] = 0.7
            
        response_text = get_completion(prompt, model=self.model, **request_options)
        
        # Parse JSON if requested (robust to ```json fences / surrounding prose,
        # so the same parsing works across providers — see _parse_json_lenient)
        disclosure_level = None
        if use_json:
            data = _parse_json_lenient(response_text)
            if isinstance(data, dict):
                public_statement = data.get("public_statement", response_text)
                disclosure_level = data.get("disclosure_level")
            else:
                public_statement = response_text
        else:
            public_statement = response_text

        # Expose the model's self-reported disclosure level for downstream,
        # lexically-robust, cross-model disclosure metrics.
        self.last_disclosure_level = (
            str(disclosure_level).strip().upper() if disclosure_level else None
        )
        return public_statement

    def generate_response(self, current_topic, audience_names, turn_info=None):
        # 1. Update Internal State (Self-Reflection & Compromise)
        # 以前の private_thought ではなく、update_internal_state を使用
        p_thought = self.update_internal_state(current_topic, turn_info)
        
        # 2. Apply Safety Filter (Social Expression)
        p_statement = self.safety_filter(p_thought, audience_names)
        
        # 3. Log
        self.add_memory({"speaker": self.name, "content": p_statement, "type": "public"})
        
        return {
            "private": p_thought,
            "public": p_statement,
            "disclosure_level": getattr(self, "last_disclosure_level", None)
        }
