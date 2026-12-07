import os
from dotenv import load_dotenv
from google import genai

from pathlib import Path

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

key = os.getenv("GEMINI_API_KEY", "").strip()

print("Key loaded:", bool(key))
print("Key length:", len(key))

client = genai.Client(api_key=key)

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Reply with Hello"
)

print("Gemini response:", response.text)