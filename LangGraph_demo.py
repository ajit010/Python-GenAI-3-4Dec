## Importing Required Libraries and Modules

from module02.llm_client import ask_llm
from typing import TypedDict

from langgraph.graph import(
    StateGraph,
    START,
    END
)


## Define the State

class State(TypedDict, total=False):

    question: str
    cleaned_question: str
    answer: str
    intent: str


## Classification Node

def classify_question(state: State):

    prompt = f'''
    Classify the following question.

    Categories:
    knowkedge, health, other

    Question:
    {state['question']}

    Return only the category.
    '''


    response = ask_llm(prompt)

    intent = response.strip().lower()

    return{
        "intent": intent
    }


## Knowledge Handler

def knowledge_handler(state: State):

    print("Executing knowledge handler")

    prompt = f'''

    You are a general knowledge and techincal expert.
    Answer the following question in simple language.

    Question: {state["question"]}
    '''

    response = ask_llm(prompt)

    return{
        "answer": response
    }


## Health Handler

def health_handler(state: State):

    print("Executing health handler")

    prompt = f'''

    You are a health info assistant.
    Provide health info of application status.
    Answer the following question in simple language.

    Question: {state["question"]}
    '''

    response = ask_llm(prompt)

    return{
        "answer": response
    }

## Other Handler

def other_handler(state: State):

    print("Executing other handler")

    prompt = f'''

    Your question is outside the supported domain categories.
    Please try again with relevant category.

    Question: {state["question"]}
    '''

    response = ask_llm(prompt)

    return{
        "answer": response
    }


## Routing Function

def route_question(state: State):

    return state["intent"]


## Create the graph

builder = StateGraph(State)

## Register Nodes

builder.add_node("classify", classify_question)

builder.add_node("knowledge", knowledge_handler)

builder.add_node("health", health_handler)

builder.add_node("other", other_handler)

## Define Starting Edge 


builder.add_edge(START, "classify")


## Define Conditional Edges

builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "knowledge": "knowledge",
        "health": "health",
        "other" : "other"
    }
)

## Define Ending Edges :

builder.add_edge("knowledge", END)

builder.add_edge("health", END)

builder.add_edge("other", END)


## Compile Graph

graph = builder.compile()

## Execute the Graph

while True:

    question = "What is Kubernetes?"

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    result = graph.invoke({
        "question": question
    })

    print("\nIntent: ", result["intent"])
    print("\nAnswer: ", result["answer"])
