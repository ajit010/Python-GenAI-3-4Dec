from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)


class State(TypedDict, total=False):

    question: str
    cleaned_question: str
    answer: str


def clean_question(state):

    print("Executing CLEAN node")

    return {
        "cleaned_question":
            state["question"].strip()
    }


def respond(state):

    print("Executing RESPOND node")

    return {
        "answer": (
            f"Question received: "
            f"{state['cleaned_question']}"
        )
    }


builder = StateGraph(State)

builder.add_node("clean", clean_question)

builder.add_node("respond", respond)

builder.add_edge(START, "clean")

builder.add_edge("clean", "respond")

builder.add_edge("respond", END)

graph = builder.compile()


if __name__ == "__main__":

    result = graph.invoke({
        "question": "  What is RAG?  "
    })

    print("\nFinal workflow state:")

    print(result)