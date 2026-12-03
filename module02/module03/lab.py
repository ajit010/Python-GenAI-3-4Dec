import argparse
import re

from pathlib import Path

import chromadb

from openai import APIError

from embedding_client import (
    generate_embeddings,
    cosine_similarity,
    EMBEDDING_MODEL,
    PROVIDER,
    BASE_URL
)

from documents import DOCUMENTS


DB_PATH = Path(__file__).resolve().parent / "chroma_db"

safe_model_name = re.sub(
    r"[^a-z0-9_-]",
    "_",
    EMBEDDING_MODEL.lower()
)

COLLECTION_NAME = (
    f"enterprise_{PROVIDER}_{safe_model_name}_v1"
)


def get_collection():

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": EMBEDDING_MODEL,
            "provider": PROVIDER,
            "base_url": BASE_URL
        }
    )

    metadata = collection.metadata or {}

    if (
        metadata.get("embedding_model") != EMBEDDING_MODEL
        or metadata.get("provider") != PROVIDER
        or metadata.get("base_url") != BASE_URL
    ):
        raise ValueError(
            "Collection embedding configuration mismatch."
        )

    return collection


def compare_sentences():

    sentences = [
        "Application is unavailable.",
        "The service is not responding.",
        "The employee submitted a leave request."
    ]

    vectors = generate_embeddings(sentences)

    print("Embedding dimensions:", len(vectors[0]))

    print("\nComparing sentence 1 with sentence 2:")

    print(
        "Cosine similarity:",
        round(cosine_similarity(
            vectors[0],
            vectors[1]
        ), 4)
    )

    print("\nComparing sentence 1 with sentence 3:")

    print(
        "Cosine similarity:",
        round(cosine_similarity(
            vectors[0],
            vectors[2]
        ), 4)
    )


def ingest_documents():

    collection = get_collection()

    texts = [
        doc["title"] + "\n" + doc["text"]
        for doc in DOCUMENTS
    ]

    embeddings = generate_embeddings(texts)

    ids = [
        doc["id"]
        for doc in DOCUMENTS
    ]

    metadata = [
        {
            "title": doc["title"],
            "department": doc["department"],
            "category": doc["category"],
            "status": doc["status"]
        }
        for doc in DOCUMENTS
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata
    )

    print("\nIngestion completed successfully.")

    print("Embedding model:", EMBEDDING_MODEL)
    print("Embedding dimensions:", len(embeddings[0]))
    print("Collection:", COLLECTION_NAME)
    print("Documents stored:", collection.count())
    print("Database path:", DB_PATH)


def list_documents():

    collection = get_collection()

    result = collection.get(
        include=["metadatas"]
    )

    print("\n=== STORED DOCUMENTS ===")

    for doc_id, metadata in zip(
        result["ids"],
        result["metadatas"]
    ):

        print(
            doc_id,
            "|",
            metadata["title"],
            "|",
            metadata["department"],
            "|",
            metadata["status"]
        )


def search_documents(
    question,
    top_k=3,
    department=None,
    approved_only=False
):

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError(
            "Collection is empty. Run ingest first."
        )

    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    query_vector = generate_embeddings(
        [question],
        is_query=True
    )[0]

    filters = []

    if department:
        filters.append({
            "department": department.upper()
        })

    if approved_only:
        filters.append({
            "status": "approved"
        })

    parameters = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, collection.count()),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if len(filters) == 1:
        parameters["where"] = filters[0]

    elif len(filters) > 1:
        parameters["where"] = {
            "$and": filters
        }

    result = collection.query(**parameters)

    matches = []

    for doc_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):

        matches.append({
            "id": doc_id,
            "text": text,
            "metadata": metadata,
            "distance": distance
        })

    return matches


def display_results(matches):

    print("\n=== SEARCH RESULTS ===")

    if not matches:
        print("No matching documents.")
        return

    for rank, match in enumerate(matches, start=1):

        metadata = match["metadata"]

        print(f"\nRank: {rank}")
        print("Document ID:", match["id"])
        print("Title:", metadata["title"])
        print("Department:", metadata["department"])
        print("Status:", metadata["status"])
        print(
            "Cosine distance:",
            round(match["distance"], 4)
        )
        print("Content:", match["text"])


def keyword_search(question):

    query_words = set(
        re.findall(r"\w+", question.lower())
    )

    results = []

    for doc in DOCUMENTS:

        text = doc["title"] + " " + doc["text"]

        doc_words = set(
            re.findall(r"\w+", text.lower())
        )

        matched_words = query_words & doc_words

        if matched_words:

            results.append((
                len(matched_words),
                doc["title"],
                sorted(matched_words)
            ))

    results.sort(reverse=True)

    print("\n=== KEYWORD SEARCH RESULTS ===")

    if not results:
        print("No exact word matches.")
        return

    for score, title, words in results:

        print("\nTitle:", title)
        print("Matching word count:", score)
        print("Matched words:", words)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "compare",
            "ingest",
            "list",
            "search",
            "keyword"
        ]
    )

    parser.add_argument(
        "--question",
        default="Why is the application unavailable?"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--department",
        default=None
    )

    parser.add_argument(
        "--approved-only",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.mode == "compare":
            compare_sentences()

        elif args.mode == "ingest":
            ingest_documents()

        elif args.mode == "list":
            list_documents()

        elif args.mode == "search":

            matches = search_documents(
                question=args.question,
                top_k=args.top_k,
                department=args.department,
                approved_only=args.approved_only
            )

            display_results(matches)

        elif args.mode == "keyword":
            keyword_search(args.question)

    except APIError as error:

        print("Embedding API error:", error.__class__.__name__)

    except ValueError as error:

        print("ERROR:", error)

    