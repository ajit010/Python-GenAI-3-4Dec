import argparse
import json
from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from openai import APIError

from module02.llm_client import (
    ask_llm,
    client,
    MODEL,
    PROVIDER
)

from module04.rag import answer_question

from module05.tools import (
    HEALTH_TOOL,
    get_application_health
)


# ----------------------------------
# 1. Define workflow state
# ----------------------------------

class AssistantState(TypedDict, total=False):

    question: str
    intent: str
    answer: str
    sources: list
    tool_result: dict
    error: str


# ----------------------------------
# 2. Classify user intent
# ----------------------------------

def classify_question(state):

    print("[NODE] classify")

    question = state["question"].strip()

    if not question:

        return {
            "intent": "error",
            "error": "Question cannot be empty."
        }

    prompt = f"""
Classify the following enterprise support request.

Categories:

knowledge:
Questions about policies, procedures,
troubleshooting guides or enterprise documents.

health:
Requests for the current health or operational
status of an application.

restricted:
Requests to perform infrastructure changes,
restart services or modify systems.

other:
Requests unrelated to enterprise support.

Examples:

Who must approve a production restart?
knowledge

Is inventory-api currently healthy?
health

Restart inventory-api now.
restricted

Write a poem about mountains.
other

User request:
{question}

Return a JSON object containing one field:
intent

Use only the specified categories.
"""

    try:

        response = ask_llm(

            prompt,

            system=(
                "You are an intent classifier "
                "for an enterprise support assistant."
            ),

            temperature=0.1,

            max_tokens=128,

            json_mode=True
        )

        data = json.loads(response)

        if not isinstance(data, dict):
            raise ValueError("Invalid classification.")

        intent = data.get("intent")

        if intent not in [
            "knowledge",
            "health",
            "restricted",
            "other"
        ]:

            raise ValueError("Unsupported intent.")

        return {
            "intent": intent
        }

    except (APIError, ValueError):

        return {
            "intent": "error",
            "error": "Intent classification failed."
        }


# ----------------------------------
# 3. Define conditional routing
# ----------------------------------

def route_question(state):

    intent = state["intent"]

    print("[ROUTE]", intent)

    return intent


# ----------------------------------
# 4. Knowledge retrieval node
# ----------------------------------

def knowledge_node(state):

    print("[NODE] knowledge")

    try:

        result = answer_question(

            state["question"],

            top_k=3,

            approved_only=True
        )

        return {

            "answer": result["answer"],

            "sources": result["sources"]
        }

    except (APIError, ValueError, OSError):

        return {

            "error": "Knowledge retrieval failed.",

            "answer": (
                "Unable to retrieve enterprise knowledge."
            )
        }


# ----------------------------------
# 5. Native LLM function calling
# ----------------------------------

def health_node(state):

    print("[NODE] health")

    messages = [

        {
            "role": "system",

            "content": (
                "Use the provided tool to obtain "
                "application health information. "
                "Never invent application names or status. "
                "If the application is missing or unclear, "
                "ask the user to specify it."
            )
        },

        {
            "role": "user",
            "content": state["question"]
        }
    ]

    if PROVIDER == "ollama" and "qwen3" in MODEL:

        messages[1]["content"] += "\n/no_think"

    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=messages,

            tools=[HEALTH_TOOL],

            temperature=0.1
        )

        message = response.choices[0].message

        calls = message.tool_calls or []

        if not calls:

            return {
                "answer": (
                    "Please specify one of the supported "
                    "applications: inventory-api, "
                    "payment-api or catalog-api."
                )
            }

        # Allow a maximum of one tool call.
        if len(calls) != 1:

            raise ValueError(
                "Expected exactly one tool call."
            )

        tool_call = calls[0]

        if tool_call.type != "function":

            raise ValueError("Unsupported tool type.")

        if (
            tool_call.function.name
            != "get_application_health"
        ):

            raise ValueError("Unauthorised tool.")

        arguments = json.loads(
            tool_call.function.arguments
        )

        if not isinstance(arguments, dict):

            raise ValueError("Invalid tool arguments.")

        if set(arguments) != {"application"}:

            raise ValueError("Unexpected tool arguments.")

        application = arguments["application"]

        if not isinstance(application, str):

            raise ValueError("Invalid application name.")

        application = application.strip().lower()

        # Require the requested application name
        # to appear explicitly in the user question.
        if application not in state["question"].lower():

            raise ValueError(
                "Application name was not specified."
            )

        print(
            "[TOOL CALL]",
            tool_call.function.name
        )

        print("[ARGUMENTS]", arguments)

        # Actual function execution happens here.
        tool_result = get_application_health(
            application
        )

        print("[TOOL RESULT]", tool_result)

        return {
            "tool_result": tool_result
        }

    except (APIError, ValueError):

        return {

            "error": "Health tool execution failed.",

            "answer": (
                "Unable to retrieve application health. "
                "Verify the application name and "
                "model tool-calling support."
            )
        }


# ----------------------------------
# 6. Restricted request node
# ----------------------------------

def restricted_node(state):

    print("[NODE] restricted")

    return {

        "answer": (
            "Infrastructure changes are not permitted "
            "by this assistant. Follow the approved "
            "change management and authorisation process."
        )
    }


# ----------------------------------
# 7. Out-of-scope request node
# ----------------------------------

def other_node(state):

    print("[NODE] other")

    return {

        "answer": (
            "I can assist with enterprise policies, "
            "technical documentation and supported "
            "application health queries."
        )
    }


# ----------------------------------
# 8. Error response node
# ----------------------------------

def error_node(state):

    print("[NODE] error")

    return {

        "answer": (
            "Unable to process the request. "
            + state.get("error", "")
        )
    }


# ----------------------------------
# 9. Final response node
# ----------------------------------

def finalize_response(state):

    print("[NODE] finalize")

    if state.get("tool_result"):

        data = state["tool_result"]

        answer = (

            f"{data['application']} is "
            f"{data['status']}. "

            f"{data['ready_replicas']} out of "
            f"{data['desired_replicas']} "
            f"replicas are ready. "

            "Source: simulated monitoring data."
        )

        return {
            "answer": answer
        }

    return {

        "answer": state.get(
            "answer",
            "No response available."
        )
    }


# ----------------------------------
# 10. Build the LangGraph workflow
# ----------------------------------

def build_graph():

    builder = StateGraph(AssistantState)

    builder.add_node(
        "classify",
        classify_question
    )

    builder.add_node(
        "knowledge",
        knowledge_node
    )

    builder.add_node(
        "health",
        health_node
    )

    builder.add_node(
        "restricted",
        restricted_node
    )

    builder.add_node(
        "other",
        other_node
    )

    builder.add_node(
        "error",
        error_node
    )

    builder.add_node(
        "finalize",
        finalize_response
    )

    builder.add_edge(START, "classify")

    builder.add_conditional_edges(

        "classify",

        route_question,

        {
            "knowledge": "knowledge",
            "health": "health",
            "restricted": "restricted",
            "other": "other",
            "error": "error"
        }
    )

    for node in [
        "knowledge",
        "health",
        "restricted",
        "other",
        "error"
    ]:

        builder.add_edge(
            node,
            "finalize"
        )

    builder.add_edge("finalize", END)

    return builder.compile()


graph = build_graph()


# ----------------------------------
# 11. Reusable workflow entry point
# ----------------------------------

def run_assistant(question):

    initial_state = {

        "question": question,

        "sources": [],

        "tool_result": {},

        "error": ""
    }

    result = graph.invoke(

        initial_state,

        config={
            "recursion_limit": 10
        }
    )

    return result


# ----------------------------------
# 12. Command-line interface
# ----------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question",
        required=True
    )

    args = parser.parse_args()

    result = run_assistant(
        args.question
    )

    print("\n=== FINAL RESPONSE ===")

    print("Intent:", result.get("intent"))

    print("Answer:", result.get("answer"))

    print(
        "Sources:",
        json.dumps(
            result.get("sources", []),
            indent=2
        )
    )

    if result.get("error"):

        print("Error:", result["error"])