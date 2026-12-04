import argparse
import json

from openai import APIError

from module04.rag import (
    load_documents,
    create_chunks,
    ingest_documents,
    retrieve,
    build_prompt,
    answer_question
)


def show_matches(matches):

    print("\n=== RETRIEVED CHUNKS ===")

    if not matches:
        print("No matching chunks.")

    for match in matches:

        print("\nSource ID:", match["id"])

        print(
            "Document:",
            match["metadata"]["source"]
        )

        print(
            "Status:",
            match["metadata"]["status"]
        )

        print(
            "Distance:",
            round(match["distance"], 4)
        )

        print("Content:", match["text"])


def evaluate():

    cases = [

        {
            "question": (
                "Who must approve a production "
                "application restart?"
            ),
            "source": "production_change_policy.pdf",
            "expected": "incident manager"
        },

        {
            "question": (
                "What should engineers verify when "
                "database connection timeouts occur?"
            ),
            "source": "database_runbook.txt",
            "expected": "database availability"
        },

        {
            "question": (
                "How many days of annual leave "
                "are employees entitled to?"
            ),
            "source": "employee_policy.txt",
            "expected": "24"
        },

        {
            "question": (
                "What is the company's policy "
                "for repairing washing machines?"
            ),
            "source": None,
            "expected": "Insufficient information."
        }
    ]

    retrieval_pass = 0
    retrieval_total = 0
    answer_pass = 0

    for index, case in enumerate(cases, start=1):

        print(f"\n=== TEST CASE {index} ===")

        print("Question:", case["question"])

        result = answer_question(
            case["question"],
            top_k=3
        )

        retrieved_files = {

            match["metadata"]["source"]

            for match in result["retrieved"]
        }

        if case["source"]:

            retrieval_total += 1

            hit = case["source"] in retrieved_files

            retrieval_pass += int(hit)

            print(
                "Expected source retrieval:",
                "PASS" if hit else "FAIL"
            )

        else:

            print(
                "Expected source retrieval: N/A"
            )

        answer_ok = (

            case["expected"].lower()

            in result["answer"].lower()
        )

        if case["source"]:

            cited_files = {
                source["document"]
                for source in result["sources"]
            }

            answer_ok = (
                answer_ok
                and case["source"] in cited_files
            )

        else:

            answer_ok = (

                result["answer"].strip()
                == "Insufficient information."

                and not result["sources"]
            )

        answer_pass += int(answer_ok)

        print("Answer:", result["answer"])

        print(
            "Basic answer check:",
            "PASS" if answer_ok else "FAIL"
        )

    print("\n=== EVALUATION SUMMARY ===")

    print(
        "Retrieval hits:",
        f"{retrieval_pass}/{retrieval_total}"
    )

    print(
        "Answer checks passed:",
        f"{answer_pass}/{len(cases)}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "mode",

        choices=[
            "load",
            "chunks",
            "ingest",
            "retrieve",
            "prompt",
            "ask",
            "evaluate"
        ]
    )

    parser.add_argument(
        "--question",
        default="Who must approve a production restart?"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=350
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=60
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
        "--include-drafts",
        action="store_true"
    )

    args = parser.parse_args()

    approved_only = not args.include_drafts

    if args.mode == "load":

        records = load_documents()

        for record in records:

            print("\nSource:", record["source"])
            print("Page:", record["page"])
            print("Text length:", len(record["text"]))
            print("Preview:", record["text"][:150])

    elif args.mode == "chunks":

        chunks = create_chunks(
            load_documents(),
            args.chunk_size,
            args.overlap
        )

        print("Total chunks:", len(chunks))

        for chunk in chunks[:4]:

            print("\nChunk ID:", chunk["id"])
            print("Length:", len(chunk["text"]))
            print(chunk["text"])

    elif args.mode == "ingest":

        result = ingest_documents(
            args.chunk_size,
            args.overlap
        )

        print(
            json.dumps(result, indent=2)
        )

    elif args.mode in ["retrieve", "prompt"]:

        matches = retrieve(
            args.question,
            top_k=args.top_k,
            department=args.department,
            approved_only=approved_only
        )

        if args.mode == "retrieve":
            show_matches(matches)

        else:
            print(
                build_prompt(
                    args.question,
                    matches
                )
            )

    elif args.mode == "ask":

        result = answer_question(
            args.question,
            top_k=args.top_k,
            department=args.department,
            approved_only=approved_only
        )

        print("\n=== FINAL ANSWER ===")

        print(result["answer"])

        print("\n=== SOURCE REFERENCES ===")

        print(
            json.dumps(
                result["sources"],
                indent=2
            )
        )

    elif args.mode == "evaluate":

        evaluate()


if __name__ == "__main__":

    try:

        main()

    except (
        ValueError,
        FileNotFoundError,
        APIError
    ) as error:

        print("ERROR:", error)