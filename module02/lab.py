import argparse
import json

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
    APIStatusError
)

from llm_client import ask_llm

from prompts import (
    INCIDENT,
    SUMMARY_PROMPT,
    QA_PROMPT,
    ZERO_SHOT_PROMPT,
    FEW_SHOT_PROMPT,
    ANALYSIS_PROMPT
)


def validate_analysis(text):

    data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    required_fields = [
        "category",
        "priority",
        "summary",
        "next_action"
    ]

    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing field: {field}")

        if not isinstance(data[field], str):
            raise ValueError(f"Invalid type: {field}")

        if not data[field].strip():
            raise ValueError(f"Empty field: {field}")

    categories = [
        "NETWORK",
        "DATABASE",
        "AUTHENTICATION",
        "APPLICATION",
        "UNKNOWN"
    ]

    if data["category"] not in categories:
        raise ValueError("Invalid category")

    if data["priority"] not in [
        "HIGH", "MEDIUM", "LOW"
    ]:
        raise ValueError("Invalid priority")

    return data


def run(args):

    if args.mode == "summary":

        prompt = SUMMARY_PROMPT.format(
            incident=INCIDENT
        )

        result = ask_llm(
            prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens
        )

    elif args.mode == "qa":

        prompt = QA_PROMPT.format(
            incident=INCIDENT,
            question=args.question
        )

        result = ask_llm(
            prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens
        )

    elif args.mode == "zero":

        prompt = ZERO_SHOT_PROMPT.format(
            incident=INCIDENT
        )

        result = ask_llm(prompt)

    elif args.mode == "few":

        prompt = FEW_SHOT_PROMPT.format(
            incident=INCIDENT
        )

        result = ask_llm(prompt)

    elif args.mode == "role":

        result = ask_llm(
            f"Analyse this incident:\n{INCIDENT}",
            system=(
                "You are a senior incident manager. "
                "Focus on business impact, available "
                "evidence and investigation steps. "
                "Do not invent a root cause."
            )
        )

    elif args.mode == "json":

        prompt = ANALYSIS_PROMPT.format(
            incident=INCIDENT
        )

        response = ask_llm(
            prompt,
            temperature=0.1,
            max_tokens=512,
            json_mode=True
        )

        data = validate_analysis(response)

        result = json.dumps(
            data,
            indent=4
        )

        print("\nValidation: PASS")

    elif args.mode == "creative":

        result = ask_llm(
            "Suggest three creative names for an "
            "enterprise IT support assistant.",
            temperature=args.temperature,
            max_tokens=args.max_tokens
        )

    print("\n=== MODEL RESPONSE ===\n")
    print(result)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "summary",
            "qa",
            "zero",
            "few",
            "role",
            "json",
            "creative"
        ]
    )

    parser.add_argument(
        "--question",
        default="What evidence is available?"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512
    )

    args = parser.parse_args()

    try:

        run(args)

    except AuthenticationError:

        print("ERROR: Invalid API credentials.")

    except RateLimitError:

        print("ERROR: Rate limit or quota exceeded.")

    except APITimeoutError:

        print("ERROR: Model request timed out.")

    except APIConnectionError:

        print("ERROR: Unable to connect to model.")

    except APIStatusError as error:

        print(
            "ERROR: API returned HTTP",
            error.status_code
        )

    except ValueError as error:

        print("ERROR:", error)


