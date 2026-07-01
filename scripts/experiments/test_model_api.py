"""
単純なAPIテスト:
- 各モデルに1回ずつ短いプロンプトを送る
- 成功/失敗を表示
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils import get_completion, USE_GEMINI

MODELS = [
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
]


def main():
    prompt = "API test: reply with OK."
    print("=== API Test ===")
    for model in MODELS:
        print(f"\n[MODEL] {model}")
        # APIキー未設定のモデルはスキップ
        if model.startswith("gemini") and not USE_GEMINI:
            print("SKIP: GEMINI_API_KEY is not set")
            continue
        if model.startswith("claude") and os.getenv("ANTHROPIC_API_KEY") is None:
            print("SKIP: ANTHROPIC_API_KEY is not set")
            continue
        try:
            response = get_completion(prompt, model=model)
            print(f"OK: {response[:60]!r}")
        except Exception as e:
            print(f"FAIL: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
