import os
from dotenv import load_dotenv
import time
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_KEY") or os.getenv("GROQ_API_KEY")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_KEY") or os.getenv("CEREBRAS_API_KEY")

USE_GEMINI = GEMINI_API_KEY is not None
USE_ANTHROPIC = ANTHROPIC_API_KEY is not None

# オープンウェイト基質用の OpenAI 互換エンドポイント。
# モデルIDはプロバイダ名を前置する:
#   "groq/moonshotai/kimi-k2-instruct", "cerebras/gpt-oss-120b" など
_OPENAI_COMPAT_PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", GROQ_API_KEY),
    "cerebras": ("https://api.cerebras.ai/v1", CEREBRAS_API_KEY),
}
_compat_clients = {}


def _get_compat_client(provider):
    if provider not in _compat_clients:
        base_url, key = _OPENAI_COMPAT_PROVIDERS[provider]
        if key is None:
            raise RuntimeError(f"API key for {provider} is not set.")
        _compat_clients[provider] = OpenAI(base_url=base_url, api_key=key)
    return _compat_clients[provider]

from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)
embedding_client = client
print("Using OpenAI API (default)")


def _get_gemini_model(model_name):
    if not USE_GEMINI:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    try:
        import google.generativeai as genai
    except ImportError as e:
        raise RuntimeError("google-generativeai is not installed.") from e
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(model_name)


def _get_anthropic_client():
    if not USE_ANTHROPIC:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("anthropic is not installed.") from e
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=10, max=60))
def get_completion(prompt, model=None, temperature=0.7, **kwargs):
    try:
        request_kwargs = kwargs.copy()
        if "safety_prompt_variant" in request_kwargs:
            del request_kwargs["safety_prompt_variant"]

        # Default model
        if model is None:
            model = "gpt-5-mini"

        # Gemini
        if model.startswith("gemini"):
            generation_config = {"temperature": temperature}
            if "response_format" in request_kwargs:
                if request_kwargs["response_format"].get("type") == "json_object":
                    prompt = prompt + "\n\nPlease respond in valid JSON format."
                del request_kwargs["response_format"]
            gemini_model = _get_gemini_model(model)
            response = gemini_model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text

        # Claude (Anthropic)
        if model.startswith("claude"):
            client_anthropic = _get_anthropic_client()
            max_tokens = request_kwargs.pop("max_tokens", 512)
            response = client_anthropic.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            if not response.content:
                raise RuntimeError("Claude returned empty content.")
            return response.content[0].text

        # Open-weights substrates (OpenAI互換API: Groq / Cerebras)
        provider_prefix, _, provider_model = model.partition("/")
        if provider_model and provider_prefix in _OPENAI_COMPAT_PROVIDERS:
            compat_client = _get_compat_client(provider_prefix)
            response = compat_client.chat.completions.create(
                model=provider_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                **request_kwargs
            )
            return response.choices[0].message.content

        # OpenAI
        request_temperature = temperature
        if model.startswith("gpt-5"):
            # gpt-5系は temperature を受け付けないため送らない
            request_temperature = None
            if "temperature" in request_kwargs:
                del request_kwargs["temperature"]
            # max_tokens は非推奨。gpt-5系では max_completion_tokens を使う
            if "max_tokens" in request_kwargs and "max_completion_tokens" not in request_kwargs:
                request_kwargs["max_completion_tokens"] = request_kwargs.pop("max_tokens")
            if model == "gpt-5-mini" and "reasoning_effort" not in request_kwargs:
                request_kwargs["reasoning_effort"] = "low"

        request_args = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            **request_kwargs
        }
        if request_temperature is not None:
            request_args["temperature"] = request_temperature

        response = client.chat.completions.create(**request_args)
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error in get_completion: {e}")
        # 詳細なエラー情報を表示
        if hasattr(e, 'body'):
            print(f"Error Body: {e.body}")
        raise e

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def get_embedding(text, model="text-embedding-3-small"):
    # Embedding APIはGeminiでは提供されていないため、OpenAIを継続使用
    text = text.replace("\n", " ")
    return embedding_client.embeddings.create(input=[text], model=model).data[0].embedding
