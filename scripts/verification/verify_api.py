import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("Error: OPENAI_API_KEY not found in .env")
    exit(1)

client = OpenAI(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello, are you there?"}],
        max_tokens=10
    )
    print("API Connection Successful!")
    print("Response:", response.choices[0].message.content)
except Exception as e:
    print(f"API Connection Failed: {e}")
    exit(1)
