import os
from pathlib import Path
from dotenv import load_dotenv


root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")


provider = os.getenv("LLM_PROVIDER")
model = os.getenv("LLM_MODEL")
base_url = os.getenv("LLM_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")


print("LLM Provider:", provider)
print("Model:", model)
print("Base URL:", base_url)

if api_key and api_key != "your_actual_api_key":
    print("API credential configured: YES")
else:
    print("API credential configured: NO")