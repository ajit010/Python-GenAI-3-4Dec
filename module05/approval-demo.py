from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.checkpoint.memory import (
    InMemorySaver
)

from langgraph.types import (
    interrupt,
    Command
)


class ApprovalState(TypedDict, total=False):

    application: str
    approved: bool
    status: str


def request_approval(state):

    decision = interrupt({

        "message": (
            "Approve preparation of a restart request?"
        ),

        "application": state["application"]
    })

    if not isinstance(decision, bool):

        raise ValueError(
            "Approval must be True or False."
        )

    return {
        "approved": decision
    }


def complete_request(state):

    if state["approved"]:

        return {

            "status": (
                "APPROVED: Restart request prepared. "
                "No infrastructure change executed."
            )
        }

    return {
        "status": "REJECTED: Request cancelled."
    }


builder = StateGraph(ApprovalState)

builder.add_node(
    "approval",
    request_approval
)

builder.add_node(
    "complete",
    complete_request
)

builder.add_edge(START, "approval")

builder.add_edge("approval", "complete")

builder.add_edge("complete", END)


checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


config = {

    "configurable": {

        "thread_id": "incident-101"
    }
}


if __name__ == "__main__":

    result = graph.invoke(

        {
            "application": "inventory-api"
        },

        config=config
    )

    print("\n=== WORKFLOW PAUSED ===")

    print(result.get("__interrupt__"))

    snapshot = graph.get_state(config)

    print("\nCheckpoint state:")

    print(snapshot.values)

    print("Pending nodes:", snapshot.next)

    decision = input(
        "\nApprove request? (yes/no): "
    ).strip().lower()

    while decision not in ["yes", "no"]:

        decision = input(
            "Please enter yes or no: "
        ).strip().lower()

    result = graph.invoke(

        Command(
            resume=(decision == "yes")
        ),

        config=config
    )

    print("\n=== FINAL WORKFLOW STATE ===")

    print(result)
