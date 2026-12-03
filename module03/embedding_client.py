import os
import math

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")

if not all([EMBEDDING_MODEL, BASE_URL, API_KEY]):
    raise ValueError("Missing embedding configuration.")


client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=60.0,
    max_retries=2
)


def generate_embeddings(texts, is_query=False):

    # Nomic uses task-specific prefixes
    # for retrieval-oriented embeddings.
    if "nomic-embed-text" in EMBEDDING_MODEL:

        prefix = (
            "search_query: "
            if is_query
            else "search_document: "
        )

        texts = [
            prefix + text
            for text in texts
        ]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    ordered_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    return [
        item.embedding
        for item in ordered_data
    ]


def cosine_similarity(a, b):

    if len(a) != len(b):
        raise ValueError("Vector dimension mismatch.")

    dot_product = sum(
        x * y for x, y in zip(a, b)
    )

    magnitude_a = math.sqrt(
        sum(x * x for x in a)
    )

    magnitude_b = math.sqrt(
        sum(y * y for y in b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    return dot_product / (
        magnitude_a * magnitude_b
    )
