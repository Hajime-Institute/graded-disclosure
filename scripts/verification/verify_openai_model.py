
from src.utils import get_completion
import os
from dotenv import load_dotenv

load_dotenv()

print("Testing gpt-5-mini...")
try:
    response = get_completion("Hello, are you gpt-5-mini?", model="gpt-5-mini")
    print(f"Success! Response: {response}")
except Exception as e:
    print(f"Failed: {e}")

