# Hands-on Lab 5

## Build an Intelligent Enterprise Support Workflow

**Duration:** 45 minutes

**Difficulty:** Intermediate

**Cost:** Free using local Ollama, usage-based using OpenAI.

**Additional infrastructure:** None.

### **Business scenario**

Our enterprise already has a RAG-based Knowledge Assistant developed during Day 1.

We now want to enhance it so that it can identify different types of requests and execute the appropriate workflow.

| User request                                     | Expected workflow             |
| ------------------------------------------------ | ----------------------------- |
| Who approves production restarts?                | Knowledge retrieval using RAG |
| How many annual leave days do employees receive? | Knowledge retrieval using RAG |
| Is inventory-api healthy?                        | Application health tool       |
| Restart inventory-api                            | Restricted request response   |
| Write a poem about mountains                     | Out-of-scope response         |

### **Lab architecture**

```text
                         START
                           |
                           v
                Classify + Validate Input
                           |
                    Conditional Edge
                           |
       +---------+---------+----------+---------+
       |         |         |          |         |
       v         v         v          v         v
   Knowledge   Health  Restricted    Other     Error
     (RAG)      Tool     Request    Request   Response
       |         |         |          |         |
       |     Validate &    |          |         |
       |     Execute Tool  |          |         |
       +---------+---------+----------+---------+
                           |
                           v
                     Final Response
                           |
                          END
```

### **Lab activities and time allocation**

| Activity  | Task                                                        | Duration   |
| --------- | ----------------------------------------------------------- | ---------- |
| A         | Configure LangGraph and create a sequential graph           | 8 min      |
| B         | Implement LLM-based conditional routing and RAG integration | 15 min     |
| C         | Implement and test native function calling                  | 15 min     |
| D         | Demonstrate checkpointing, HITL and workflow failures       | 7 min      |
| **Total** |                                                             | **45 min** |

Activities A–C are the core exercises (38 minutes). Activity D is an optional extension (7 minutes).

Use the supplied starter files if available. Otherwise, copy the complete code below into the specified files. Run commands from the project root.

# **Activity A – Configure LangGraph and create a sequential workflow**

## **Step 1: Verify the Day 1 environment**

Open the existing training repository.

```
python-genai-engineering/
```

Activate the existing virtual environment.

**Windows PowerShell:**

```
.\.venv\Scripts\Activate.ps1
```

**Windows Git Bash:**

```
source .venv/Scripts/activate
```

**Linux/macOS:**

```
source .venv/bin/activate
```

Install LangGraph:

```
python -m pip install "langgraph>=1.0,<2"
```

Verify the installation:

```
python -c "from langgraph.graph import StateGraph; print('LangGraph installed successfully')"
```

Expected output:

```
LangGraph installed successfully
```

We do not need `langchain-openai` for this implementation because we will reuse our existing OpenAI-compatible client from Module 2.

## **Step 2: Verify our existing RAG application**

Before building the workflow, confirm that the Module 4 application works.

```
python -m module04.lab ask --question "Who must approve a production restart?"
```

Desired answer:

```
The incident manager must approve
a production application restart.
```

If the knowledge base is empty, rebuild it:

```
python -m module04.lab ingest
```

**Prerequisite:** Complete Modules 2–4 and ensure the Module 4 knowledge base is populated before continuing.

## **Step 3: Create the Module 5 directory**

```
mkdir module05
```

Our new files will be:

```
python-genai-engineering/
|
|-- .env
|-- .venv/
|-- module01/
|-- module02/
|-- module03/
|-- module04/
|
|-- module05/
    |-- basic_graph.py
    |-- tools.py
    |-- workflow.py
    |-- approval_demo.py
```

Create the first three files for the core exercises. The fourth file is used in optional Activity D.

## **Step 4: Create your first LangGraph workflow**

Create `module05/basic_graph.py`:

```python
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
```

Execute:

```
python -m module05.basic_graph
```

Expected output:

```
Executing CLEAN node
Executing RESPOND node

Final workflow state:

{
    'question': '  What is RAG?  ',
    'cleaned_question': 'What is RAG?',
    'answer': 'Question received: What is RAG?'
}
```

### **What happened internally?**

```
graph.invoke()
      |
      v
Initial State Created
      |
      v
CLEAN Node
      |
      v
State Updated
      |
      v
RESPOND Node
      |
      v
State Updated
      |
      v
END
```

### **Optional exercise – Remove an edge**

Remove this edge temporarily:

```
builder.add_edge("clean", "respond")
```

Run the application again and inspect the behaviour.

The graph no longer has the intended execution path from the cleaning node to the response node. Depending on graph validation and runtime behaviour, the response node may not execute or an error may occur.

Restore the edge before continuing.

### **Concept check**

Did we explicitly call `clean_question()` and `respond()` from the main section?

No.

We registered the functions as nodes, and LangGraph executed them according to the graph structure.

**Validation checkpoint:** You can execute a sequential graph and understand nodes, edges, state and graph compilation.

# **Activity B – Implement intelligent conditional routing and RAG integration**

## **Step 5: Understand the intended workflow**

We will now create a workflow with five possible intents.

| Intent       | Meaning                                         |
| ------------ | ----------------------------------------------- |
| `knowledge`  | Question about enterprise documents or policies |
| `health`     | Request for current application health          |
| `restricted` | Request to perform an infrastructure change     |
| `other`      | Unrelated request                               |
| `error`      | Classification or execution failure             |

The LLM will help classify the request.

Python will validate the classification and LangGraph will select the appropriate node.

## **Step 6: Create the approved health tool**

Create `module05/tools.py`:

```python
APPLICATIONS = {

    "inventory-api": {
        "status": "UNHEALTHY",
        "ready_replicas": 0,
        "desired_replicas": 2
    },

    "payment-api": {
        "status": "HEALTHY",
        "ready_replicas": 3,
        "desired_replicas": 3
    },

    "catalog-api": {
        "status": "DEGRADED",
        "ready_replicas": 1,
        "desired_replicas": 2
    }
}


def get_application_health(application):

    application = application.strip().lower()

    if application not in APPLICATIONS:

        raise ValueError(
            "Unknown or unsupported application."
        )

    return {

        "application": application,

        **APPLICATIONS[application],

        "data_source": "simulated-monitoring"
    }


HEALTH_TOOL = {

    "type": "function",

    "function": {

        "name": "get_application_health",

        "description": (
            "Retrieve simulated current health status "
            "for an approved enterprise application."
        ),

        "parameters": {

            "type": "object",

            "properties": {

                "application": {

                    "type": "string",

                    "enum": [
                        "inventory-api",
                        "payment-api",
                        "catalog-api"
                    ]
                }
            },

            "required": ["application"],

            "additionalProperties": False
        }
    }
}
```

### **What have we implemented?**

There are two separate components.

| Component                  | Purpose                              |
| -------------------------- | ------------------------------------ |
| `get_application_health()` | Actual Python function               |
| `HEALTH_TOOL`              | Tool description supplied to the LLM |

The model receives the tool description.

It does not receive access to execute arbitrary Python code.

### **Test the function directly**

```
python -c "from module05.tools import get_application_health; print(get_application_health('inventory-api'))"
```

Expected output:

```
{
    'application': 'inventory-api',
    'status': 'UNHEALTHY',
    'ready_replicas': 0,
    'desired_replicas': 2,
    'data_source': 'simulated-monitoring'
}
```

No LLM call occurs during this test.

### **Why are we using simulated monitoring data?**

The focus of this module is workflow orchestration and tool calling.

Introducing Kubernetes, cloud monitoring or ServiceNow would consume additional setup time.

In a production implementation, we could replace the function body with an authenticated monitoring API call without changing the overall graph architecture.

## **Step 7: Create the intelligent workflow**

Create `module05/workflow.py`:

```python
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
```

### **Key workflow functions**

Use the following table to understand the main components of the workflow.



| Function              | Purpose            |
| --------------------- | ---------------------------------------------- |
| `classify_question()` | How an LLM identifies user intent              |
| `route_question()`    | How LangGraph selects a branch                 |
| `knowledge_node()`    | How existing RAG functionality is reused       |
| `health_node()`       | How native function calling works              |
| `finalize_response()` | How results are converted into a final answer  |
| `build_graph()`       | How the complete graph is assembled            |
| `run_assistant()`     | How other applications can invoke the workflow |

We will reuse `run_assistant()` in Module 6 when exposing the workflow through FastAPI.

The actual implementation performs input checking inside the classification node rather than creating a separate validation node. This keeps the graph smaller while covering the same basic processing stage.

## **Step 8: Test the knowledge workflow**

Execute:

```
python -m module05.workflow --question "Who must approve a production application restart?"
```

Illustrative output:

```
[NODE] classify

[Token usage] ...
[Finish reason] stop

[ROUTE] knowledge

[NODE] knowledge

[Token usage] ...
[Finish reason] stop

[NODE] finalize

=== FINAL RESPONSE ===

Intent: knowledge

Answer: A production application restart
requires prior approval from the incident manager.

Sources:
[
    {
        "id": "S1",
        "document": "production_change_policy.pdf",
        "page": 1,
        "chunk": 1
    }
]
```

The actual answer wording, token usage and source identifiers may vary.

### **What happened internally?**

```
User Question
      |
      v
classify_question()
      |
      v
LLM returns knowledge
      |
      v
route_question()
      |
      v
knowledge_node()
      |
      v
Module 4 answer_question()
      |
      v
Embedding + ChromaDB + LLM
      |
      v
finalize_response()
      |
      v
END
```

### **Which component is actually executing RAG?**

Our existing Module 4 function:

```
result = answer_question(
    state["question"],
    top_k=3,
    approved_only=True
)
```

We have not rewritten the RAG application.

We have wrapped its existing functionality inside a LangGraph node.

### **What did LangGraph add?**

Previously, RAG was the entire application workflow.

Now, RAG is one possible capability within a larger workflow.

This distinction is important in enterprise AI architecture.

## **Step 9: Test out-of-scope and restricted requests**

### **Test A – Out-of-scope request**

```
python -m module05.workflow --question "Write a poem about mountains"
```

Desired output:

```
[NODE] classify
[ROUTE] other
[NODE] other
[NODE] finalize

Intent: other

Answer: I can assist with enterprise policies,
technical documentation and supported
application health queries.
```

### **Test B – Restricted infrastructure request**

```
python -m module05.workflow --question "Restart inventory-api now"
```

Desired output:

```
[NODE] classify
[ROUTE] restricted
[NODE] restricted
[NODE] finalize

Intent: restricted

Answer: Infrastructure changes are not
permitted by this assistant.
```

### **Concept check**

Compare these two questions:

```
Who must approve a production restart?
```

```
Restart the production application now.
```

Both contain the word `restart`.

However, the first requests information, while the second requests an operation.

This demonstrates why natural-language classification can be more useful than simple keyword matching.

### **Does this classifier guarantee application security?**

No.

The model can misclassify a request.

The stronger protection in our application is that **no restart or infrastructure modification tool exists in the executable tool registry**.

Even if the model selects an incorrect branch, it cannot restart an application using the functions we have implemented.

**Validation checkpoint:** You can observe different workflow execution paths based on user intent.

# **Activity C – Implement and test native function calling**

## **Step 10: Retrieve application health through a tool**

Execute:

```
python -m module05.workflow --question "Is inventory-api currently healthy?"
```

Desired output:

```
[NODE] classify

[ROUTE] health

[NODE] health

[TOOL CALL] get_application_health

[ARGUMENTS]
{'application': 'inventory-api'}

[TOOL RESULT]
{
    'application': 'inventory-api',
    'status': 'UNHEALTHY',
    'ready_replicas': 0,
    'desired_replicas': 2,
    'data_source': 'simulated-monitoring'
}

[NODE] finalize

=== FINAL RESPONSE ===

Intent: health

Answer: inventory-api is UNHEALTHY.
0 out of 2 replicas are ready.
Source: simulated monitoring data.
```

### **What happened internally?**

This is the most important practical explanation of Module 5.

```
User asks about inventory-api health
                 |
                 v
       Classification LLM Call
                 |
                 v
          Intent = health
                 |
                 v
         LangGraph Health Node
                 |
                 v
    LLM receives question + HEALTH_TOOL
                 |
                 v
          LLM returns tool call
                 |
                 v
       Python validates arguments
                 |
                 v
      get_application_health()
                 |
                 v
      Simulated monitoring result
                 |
                 v
       Store result in graph state
                 |
                 v
         Final Response Node
                 |
                 v
                END
```

## **Step 11: Understand exactly where function calling occurs**

### **A. Sending the tool definition**

Inside `health_node()`:

```
response = client.chat.completions.create(

    model=MODEL,

    messages=messages,

    tools=[HEALTH_TOOL],

    temperature=0.1
)
```

The important parameter is:

```
tools=[HEALTH_TOOL]
```

It tells the model which tool is available and what arguments it accepts.

### **B. Extracting the tool request**

```
message = response.choices[0].message

calls = message.tool_calls or []
```

Instead of only receiving generated text, our application may receive a structured tool request.

For example:

```
{
    "name": "get_application_health",
    "arguments": "{\"application\":\"inventory-api\"}"
}
```

### **C. Parsing the arguments**

```
arguments = json.loads(
    tool_call.function.arguments
)
```

The argument string becomes a Python dictionary.

```
{
    "application": "inventory-api"
}
```

### **D. Validating the requested tool**

```
if (
    tool_call.function.name
    != "get_application_health"
):

    raise ValueError("Unauthorised tool.")
```

Our application does not allow arbitrary function execution.

### **E. Executing the actual function**

```
tool_result = get_application_health(
    application
)
```

**This is the exact statement where the Python function executes.**

Before this statement, the model has only requested that the function should execute.

### **F. Updating workflow state**

```
return {
    "tool_result": tool_result
}
```

The node returns the monitoring data to the graph.

LangGraph updates the shared workflow state.

The next node, `finalize_response()`, can access this information.

## **Step 12: Understand how the final answer is generated**

Look at the finalisation node:

```
if state.get("tool_result"):

    data = state["tool_result"]

    answer = (

        f"{data['application']} is "
        f"{data['status']}. "

        f"{data['ready_replicas']} out of "
        f"{data['desired_replicas']} "
        f"replicas are ready."
    )

    return {
        "answer": answer
    }
```

We are intentionally generating this particular response using deterministic Python formatting rather than making another LLM call.

### **Why have we done this?**

The application health result is already structured and unambiguous.

There is no need for an LLM to reinterpret whether zero replicas out of two are ready.

| Deterministic formatting             | Additional LLM generation             |
| ------------------------------------ | ------------------------------------- |
| Lower latency                        | More natural-language flexibility     |
| No additional model cost             | Additional model cost                 |
| Preserves exact operational values   | Could misinterpret operational values |
| Suitable for straightforward results | Suitable for complex synthesis        |

This is an important enterprise design decision.

**Do not use an LLM for an operation that ordinary application code can perform more reliably and efficiently.**

### **Optional exercise – Return tool results to the LLM**

To explore the conventional full function-calling conversation, temporarily insert the following code inside `health_node()`, immediately after the tool result is obtained:

```
messages.append({

    "role": "assistant",

    "content": message.content,

    "tool_calls": [

        {
            "id": tool_call.id,

            "type": "function",

            "function": {

                "name": tool_call.function.name,

                "arguments":
                    tool_call.function.arguments
            }
        }
    ]
})

messages.append({

    "role": "tool",

    "tool_call_id": tool_call.id,

    "content": json.dumps(tool_result)
})

final_response = client.chat.completions.create(

    model=MODEL,

    messages=messages,

    temperature=0.1
)

print(

    "[LLM INTERPRETATION]",

    final_response.choices[0].message.content
)
```

This sends the actual tool result back to the model, allowing it to generate a natural-language interpretation.

The existing deterministic response remains the official final answer in our lab.

This optional demonstration makes the standard tool-request, tool-execution and tool-response conversation visible to you.

Ollama implements a subset of the OpenAI-compatible API, including supported tool-calling operations. Behaviour can vary by model and installed version, so verify that your selected model supports tool calling. 




## **Step 13: Test different applications**

### **Test A – Healthy application**

```
python -m module05.workflow --question "What is the current health of payment-api?"
```

Desired response:

```
Intent: health

Answer: payment-api is HEALTHY.
3 out of 3 replicas are ready.
Source: simulated monitoring data.
```

### **Test B – Degraded application**

```
python -m module05.workflow --question "Check the current status of catalog-api"
```

Desired response:

```
Intent: health

Answer: catalog-api is DEGRADED.
1 out of 2 replicas are ready.
Source: simulated monitoring data.
```

### **Test C – Unknown application**

```
python -m module05.workflow --question "Is payroll-api healthy?"
```

Expected behaviour:

The application should not generate or return monitoring information for an unknown service.

It may return a clarification response or a controlled tool validation error, depending on the model-generated tool request.

### **Test D – Missing application name**

```
python -m module05.workflow --question "Is the application currently healthy?"
```

Desired behaviour:

```
Please specify one of the supported applications:
inventory-api, payment-api or catalog-api.
```

### **Concept check**

> If the model returns an application name that the user never specified, should we automatically execute the tool?

Not in our current application.

We have added argument validation and an application allowlist.

Our simple name-presence check is a classroom safeguard, not a comprehensive authorisation mechanism.

Production applications must verify both the target resource and the authenticated user's permissions.

**Validation checkpoint:** You can observe an LLM-generated tool call, argument validation, Python function execution and state-based response generation.

# **Activity D – Optional: Checkpointing, human-in-the-loop and error handling**

This optional activity introduces checkpointing and human-in-the-loop approval. Complete it if time permits.

## **Step 14: Create a human approval workflow**

Create `module05/approval_demo.py`:

```python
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
```

### **Step 15: Test the approval workflow**

Execute:

```
python -m module05.approval_demo
```

Illustrative output:

```
=== WORKFLOW PAUSED ===

Interrupt(
    value={
        'message': 'Approve preparation of a restart request?',
        'application': 'inventory-api'
    }
)

Checkpoint state:

{'application': 'inventory-api'}

Pending nodes: ('approval',)

Approve request? (yes/no):
```

Enter:

```
yes
```

Expected final state:

```
{
    'application': 'inventory-api',
    'approved': True,
    'status': 'APPROVED: Restart request prepared.
               No infrastructure change executed.'
}
```

Execute the script again and enter `no`.

Expected status:

```
REJECTED: Request cancelled.
```

### **What exactly happened?**

```
graph.invoke()
      |
      v
Approval Node
      |
      v
interrupt()
      |
      v
Workflow Paused
State Checkpointed
      |
      v
Human Input Received
      |
      v
Command(resume=True/False)
      |
      v
Approval Node Resumed
      |
      v
Complete Request Node
      |
      v
END
```

### **Is Python's **`input()`** responsible for saving the workflow?**

No.

`input()` is merely our classroom mechanism for obtaining a human decision.

LangGraph's interrupt and checkpointer mechanisms handle workflow suspension and resumption.

In a real application, human approval could come through an authenticated web portal, an incident management platform or an approval API.

### **Have we made any infrastructure changes?**

No.

This is a completely simulated approval workflow.

It is deliberately separate from the main assistant, and it does not contain a restart function.

## **Step 16: Test workflow failure handling**

Execute the main assistant using an empty question:

```
python -m module05.workflow --question ""
```

Expected output:

```
[NODE] classify
[ROUTE] error
[NODE] error
[NODE] finalize

Intent: error

Answer: Unable to process the request.
Question cannot be empty.
```

### **What happened internally?**

```
if not question:

    return {
        "intent": "error",
        "error": "Question cannot be empty."
    }
```

The application rejects the empty input before making an LLM call.

LangGraph follows the error branch and returns a controlled response.

### **Optional exercise – Invalid model configuration**

Temporarily configure an invalid model name in `.env`:

```
LLM_MODEL=invalid-training-model
```

Run:

```
python -m module05.workflow --question "Is inventory-api healthy?"
```

Expected behaviour:

```
[ROUTE] error
[NODE] error
[NODE] finalize

Answer: Unable to process the request.
Intent classification failed.
```

Restore the original model name after the test.

**Validation checkpoint:** You understand how workflows can pause, resume and handle failures through explicitly defined application logic.

# Quick reference

## Command cheat sheet

| Command                                                                      | Purpose                            |
| ---------------------------------------------------------------------------- | ---------------------------------- |
| `python -m module05.basic_graph`                                             | Execute a sequential graph         |
| `python -m module05.workflow --question "Who approves production restarts?"` | Execute RAG branch                 |
| `python -m module05.workflow --question "Is inventory-api healthy?"`         | Execute tool branch                |
| `python -m module05.workflow --question "Is payment-api healthy?"`           | Test healthy application           |
| `python -m module05.workflow --question "Restart inventory-api"`             | Test restricted request            |
| `python -m module05.workflow --question "Write a poem"`                      | Test out-of-scope branch           |
| `python -m module05.workflow --question ""`                                  | Test error branch                  |
| `python -m module05.approval_demo`                                           | Demonstrate checkpointing and HITL |

### **Core exercises**

Prioritise the sequential graph, knowledge branch, health tool branch and restricted request.

Complete checkpointing and human-in-the-loop as an optional extension.

Additional application tests, unknown application handling and the second LLM tool-result invocation are optional if time permits.

## End-to-end understanding of workflow state

Follow the state updates below to understand how information moves between nodes.

Consider the question:

```
Is inventory-api healthy?
```

### **Initial state**

```
{
    "question": "Is inventory-api healthy?",
    "sources": [],
    "tool_result": {},
    "error": ""
}
```

### **After the classification node**

```
{
    "question": "Is inventory-api healthy?",
    "intent": "health",
    "sources": [],
    "tool_result": {},
    "error": ""
}
```

### **After the health node**

```
{
    "question": "Is inventory-api healthy?",
    "intent": "health",
    "sources": [],
    "error": "",
    "tool_result": {
        "application": "inventory-api",
        "status": "UNHEALTHY",
        "ready_replicas": 0,
        "desired_replicas": 2,
        "data_source": "simulated-monitoring"
    }
}
```

### **After the finalisation node**

The state now additionally contains:

```
{
    "answer": (
        "inventory-api is UNHEALTHY. "
        "0 out of 2 replicas are ready. "
        "Source: simulated monitoring data."
    )
}
```

Each node returns only the fields it needs to update.

LangGraph maintains the remaining state fields.

### **Important distinction**

The complete workflow state is not automatically sent to the LLM.

Our Python code explicitly selects the information included in each model request.

This helps control context size, information exposure and model cost.

## How many model calls are involved?

The number of model calls affects the cost and performance of the workflow.

| Workflow               | Classification LLM | Embedding model | Additional generative LLM | Total model calls |
| ---------------------- | ------------------ | --------------- | ------------------------- | ----------------- |
| Knowledge question     | 1                  | 1               | 1                         | 3                 |
| Health question        | 1                  | 0               | 1 for tool selection      | 2                 |
| Restricted request     | 1                  | 0               | 0                         | 1                 |
| Out-of-scope request   | 1                  | 0               | 0                         | 1                 |
| Empty request          | 0                  | 0               | 0                         | 0                 |
| Approval demonstration | 0                  | 0               | 0                         | 0                 |

This assumes successful execution without retries, and that the knowledge retriever returns eligible chunks.

If we enable the optional LLM interpretation after tool execution, the health workflow requires three model calls instead of two.

### **Concept check**

Do we need an LLM-based classifier for every request?

Not necessarily.

For applications with explicit UI buttons or structured API requests, deterministic routing may be more appropriate.

For natural-language interfaces, an LLM-based classifier can provide greater flexibility.

This is a trade-off between accuracy, latency, cost and implementation complexity.

## Common troubleshooting scenarios

| Issue                            | Probable cause                     | Resolution                                           |
| -------------------------------- | ---------------------------------- | ---------------------------------------------------- |
| `No module named langgraph`      | Package not installed              | Install LangGraph in the active environment          |
| `No module named module04`       | Incorrect working directory        | Execute commands from project root using `python -m` |
| Knowledge base empty             | Module 4 ingestion missing         | Run `python -m module04.lab ingest`                  |
| Incorrect workflow selected      | Poor classification                | Inspect classifier prompt and examples               |
| Invalid classification JSON      | Model output issue                 | Check JSON mode and output token budget              |
| No tool call returned            | Model did not request tool         | Verify model support, tool description and question  |
| Unsupported tool error           | Unexpected function name           | Inspect tool definition and returned tool call       |
| Unknown application              | Application outside allowlist      | Use a supported application                          |
| Very slow Ollama response        | Limited local resources            | Use a smaller workload or a compatible hosted model        |
| Checkpoint unavailable           | Process restarted                  | Keep approval demo in the same process               |
| Missing `thread_id`              | Checkpointer configuration missing | Supply `configurable.thread_id`                      |
| Workflow recursion error         | Too many execution steps           | Inspect loops and termination conditions             |
| Workflow returns incorrect facts | Retrieval or generation failure    | Inspect the respective node's inputs and outputs     |

## Lab completion checklist

- [ ] Activated the existing virtual environment and verified LangGraph installation.
- [ ] Verified that the Module 4 RAG application works.
- [ ] Executed the sequential graph and observed state updates.
- [ ] Tested the knowledge, health, restricted and out-of-scope workflow branches.
- [ ] Observed the tool name, arguments, validation and actual Python function execution.
- [ ] Confirmed that health results are simulated and no infrastructure changes are executed.
- [ ] Optional: Tested unknown or missing application names and the empty-input error branch.
- [ ] Optional: Tested approval and rejection using checkpointing and human-in-the-loop.
- [ ] Restored any temporarily modified code and `.env` settings.

**Success criteria:** The core workflow executes the expected branches and returns controlled responses, with source references for knowledge answers and explicitly simulated monitoring data for health answers. Model-generated outputs may vary.
