import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
MODEL = os.getenv("LLM_MODEL")
BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")

if not all([MODEL, BASE_URL, API_KEY]):
    raise ValueError("Missing LLM configuration.")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0,
    max_retries=2
)


def ask_llm(
    prompt,
    system="You are a helpful IT support assistant.",
    temperature=0.3,
    max_tokens=512,
    json_mode=False
):

    messages = [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Reduce reasoning overhead for local Qwen3.
    if PROVIDER == "ollama" and "qwen3" in MODEL:
        messages[1]["content"] += "\n/no_think"

    parameters = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature
    }

    # Provider-specific output token parameter.
    if PROVIDER == "ollama":
        parameters["max_tokens"] = max_tokens
    else:
        parameters["max_completion_tokens"] = max_tokens

    if json_mode:
        parameters["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(
        **parameters
    )

    choice = response.choices[0]

    if response.usage:
        print(
            "\n[Token usage]",
            response.usage.total_tokens
        )

    print("[Finish reason]", choice.finish_reason)

    if getattr(choice.message, "refusal", None):
        raise ValueError("Model refused the request.")

    content = choice.message.content

    if not content:
        raise ValueError("Model returned no final text.")

    if choice.finish_reason != "stop":
        print("WARNING: Response may be incomplete.")

        if json_mode:
            raise ValueError("Incomplete structured response.")

    return content
