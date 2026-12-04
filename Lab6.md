# Hands-on Lab 6

## Expose the Enterprise GenAI Assistant through REST APIs

**Duration:** 35 minutes

**Difficulty:** Intermediate

**Cost:** Free using local Ollama, usage-based using OpenAI.

**Additional infrastructure:** None.

### **Business scenario**

Our enterprise wants to integrate the Knowledge and Support Assistant with its employee portal.

The portal needs to consume standard APIs for:

- Summarising incident reports.
- Answering questions from enterprise documents.
- Retrieving simulated application health information.
- Executing the intelligent LangGraph workflow.

We will expose these capabilities using FastAPI.

### **Lab architecture**

```
Browser / Swagger UI / Client Application
                    |
                    v
                Uvicorn
                    |
                    v
                FastAPI
                    |
         Authentication + Validation
                    |
     +--------------+--------------+
     |              |              |
     v              v              v
 /summarize        /ask        /assistant
     |              |              |
     v              v              v
  Module 2       Module 4       Module 5
  LLM Client       RAG          LangGraph
     |              |            /    \
     |              |           RAG   Tool
     |              |              |
     +--------------+--------------+
                    |
           Response Validation
                    |
                JSON Output
```

### **Lab activities and time allocation**

| Activity  | Task                                           | Duration   |
| --------- | ---------------------------------------------- | ---------- |
| A         | Configure FastAPI and start the server         | 7 min      |
| B         | Understand API models and test LLM integration | 8 min      |
| C         | Test RAG and LangGraph endpoints               | 12 min     |
| D         | Test authentication, validation and errors     | 8 min      |
| **Total** |                                                | **35 min** |

We will create only two new Python files and reuse the functionality from our earlier modules.

If starter files are provided, use them directly. Otherwise, copy the complete code in Steps 5 and 6 into the specified files.

# **Activity A – Configure FastAPI and start the server**

## **Step 1: Verify the existing environment**

Open your existing training project:

```
python-genai-engineering/
```

Activate the virtual environment.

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

Install the required libraries:

```
python -m pip install fastapi uvicorn "pydantic>=2,<3"
```

Verify the installation:

```
python -c "import fastapi; print(fastapi.__version__)"
```

### **Dependencies**

| Package    | Purpose                         |
| ---------- | ------------------------------- |
| `fastapi`  | REST API framework              |
| `uvicorn`  | ASGI application server         |
| `pydantic` | Request and response validation |

These packages do not require paid API keys or accounts.

## **Step 2: Verify the existing application**

Before introducing FastAPI, confirm that the Module 5 workflow is working.

```
python -m module05.workflow --question "Is inventory-api healthy?"
```

Desired response:

```
Intent: health

Answer: inventory-api is UNHEALTHY.
0 out of 2 replicas are ready.
Source: simulated monitoring data.
```

If the Module 4 knowledge base has not been created, execute:

```
python -m module04.lab ingest
```

Complete these readiness checks before starting the main exercises. If earlier modules are missing, restore the corresponding starter files first.

## **Step 3: Generate an application API key**

Run:

```
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

Python generates a random credential.

Illustrative output:

```
AbCdEf123_example_training_key
```

Copy your own generated value.

Add the following variable to the existing `.env` file:

```
APP_API_KEY=your_generated_value
```

Do not replace the existing model configuration.

### **Example `.env` for OpenAI**

```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_actual_openai_key

EMBEDDING_MODEL=text-embedding-3-small

APP_API_KEY=your_generated_value
```

### **Example `.env` for Ollama**

```
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama

EMBEDDING_MODEL=nomic-embed-text

APP_API_KEY=your_generated_value
```

### **Important**

`APP_API_KEY` is created by us locally.

We do not need to obtain it from OpenAI, Ollama or any third-party website.

Every participant can generate their own application key without paying anything.

Keep your generated key private. Ensure `.env` remains excluded from Git.

Also add the following placeholder to `.env.example`:

```
APP_API_KEY=
```

## **Step 4: Create the Module 6 directory**

```
mkdir module06
```

Our project structure will now look like:

```
python-genai-engineering/
|
|-- .venv/
|-- .env
|-- .env.example
|-- .gitignore
|
|-- module01/
|-- module02/
|-- module03/
|-- module04/
|-- module05/
|
|-- module06/
    |-- schemas.py
    |-- app.py
```

### **Responsibilities of the new files**

| File         | Responsibility                                                |
| ------------ | ------------------------------------------------------------- |
| `schemas.py` | Defines API request and response models                       |
| `app.py`     | Defines endpoints, authentication and application integration |

## **Step 5: Create the request and response schemas**

Create `module06/schemas.py`:

```python
from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ---------------------------------
# Common request configuration
# ---------------------------------

class APIRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )


# ---------------------------------
# Request models
# ---------------------------------

class SummaryRequest(APIRequest):

    text: str = Field(
        min_length=20,
        max_length=5000
    )


class AskRequest(APIRequest):

    question: str = Field(
        min_length=3,
        max_length=1000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=5
    )


class AssistantRequest(APIRequest):

    question: str = Field(
        min_length=3,
        max_length=1000
    )


# ---------------------------------
# Response models
# ---------------------------------

class HealthResponse(BaseModel):

    status: str


class SummaryResponse(BaseModel):

    summary: str


class SourceReference(BaseModel):

    id: str
    document: str
    page: int
    chunk: int


class AskResponse(BaseModel):

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )


class AssistantResponse(BaseModel):

    intent: str

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )


class ApplicationResponse(BaseModel):

    application: str
    status: str
    data_source: str

    ready_replicas: int | None = None

    desired_replicas: int | None = None
```

### **Important code explanation**

| Code                        | Responsibility                                            |
| --------------------------- | --------------------------------------------------------- |
| `str_strip_whitespace=True` | Removes surrounding whitespace from string inputs         |
| `extra="forbid"`            | Rejects unexpected request fields                         |
| `min_length`                | Prevents excessively short inputs                         |
| `max_length`                | Bounds the amount of input text                           |
| `ge` and `le`               | Establish numeric boundaries                              |
| `default_factory=list`      | Creates an independent empty list for each model instance |
| `SourceReference`           | Defines the structure of a RAG citation                   |
| `int \| None`              | Allows a value to be an integer or absent                 |

### **Why do we have separate request and response models?**

The information accepted from the user is different from the information returned by the application.

For example, a user submits a question, but the application returns an answer and supporting sources.

Also, defining a response model prevents us from unnecessarily exposing the entire LangGraph workflow state or retrieved document contents.

## **Step 6: Create the FastAPI application**

Create `module06/app.py`:

```python
import os
import secrets
import logging

from pathlib import Path
from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    Depends,
    HTTPException
)

from fastapi.security import APIKeyHeader

from openai import (
    APIError,
    APITimeoutError,
    APIConnectionError,
    RateLimitError
)

from module02.llm_client import ask_llm

from module04.rag import answer_question

from module05.workflow import run_assistant

from module05.tools import get_application_health

from module06.schemas import (
    HealthResponse,
    SummaryRequest,
    SummaryResponse,
    AskRequest,
    AskResponse,
    AssistantRequest,
    AssistantResponse,
    ApplicationResponse
)


# ---------------------------------
# 1. Load configuration
# ---------------------------------

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

APP_API_KEY = os.getenv("APP_API_KEY")

if not APP_API_KEY:

    raise RuntimeError(
        "APP_API_KEY is missing from configuration."
    )


logger = logging.getLogger(__name__)


# ---------------------------------
# 2. Create FastAPI application
# ---------------------------------

app = FastAPI(

    title="Enterprise Knowledge Assistant",

    description=(
        "Enterprise GenAI API using "
        "LLMs, RAG and LangGraph."
    ),

    version="1.0.0"
)


# ---------------------------------
# 3. API key authentication
# ---------------------------------

api_key_header = APIKeyHeader(

    name="X-API-Key",

    auto_error=False
)


def verify_api_key(
    supplied_key: str | None = Depends(
        api_key_header
    )
):

    if (
        not supplied_key

        or not secrets.compare_digest(
            supplied_key.encode("utf-8"),
            APP_API_KEY.encode("utf-8")
        )
    ):

        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key."
        )


# ---------------------------------
# 4. Common error handling
# ---------------------------------

def execute_service(function, *args, **kwargs):

    try:

        return function(*args, **kwargs)

    except APITimeoutError:

        raise HTTPException(
            status_code=504,
            detail="Model request timed out."
        )

    except RateLimitError:

        raise HTTPException(
            status_code=503,
            detail=(
                "Model service rate limit "
                "or quota exceeded."
            )
        )

    except APIConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Model service is unavailable."
        )

    except APIError:

        raise HTTPException(
            status_code=502,
            detail="Upstream model request failed."
        )

    except ValueError:

        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to process the "
                "AI application response."
            )
        )

    except Exception as error:

        logger.error(
            "Service execution failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Internal application error."
        )


# ---------------------------------
# 5. API health endpoint
# ---------------------------------

@app.get(
    "/health",
    response_model=HealthResponse
)
async def health():

    return {
        "status": "UP"
    }


# ---------------------------------
# 6. Path and query parameter demo
# ---------------------------------

@app.get(

    "/applications/{application}",

    response_model=ApplicationResponse,

    response_model_exclude_none=True,

    dependencies=[
        Depends(verify_api_key)
    ]
)
def application_health(
    application: str,
    detailed: bool = False
):

    try:

        data = get_application_health(
            application
        )

    except ValueError:

        raise HTTPException(
            status_code=404,
            detail="Application not found."
        )

    if detailed:

        return data

    return {

        "application": data["application"],

        "status": data["status"],

        "data_source": data["data_source"]
    }


# ---------------------------------
# 7. LLM summarisation endpoint
# ---------------------------------

@app.post(

    "/summarize",

    response_model=SummaryResponse,

    dependencies=[
        Depends(verify_api_key)
    ]
)
def summarize(request: SummaryRequest):

    prompt = f"""
Summarize the following content
in three concise bullet points.

Use only the supplied information.

Content:
{request.text}
"""

    result = execute_service(

        ask_llm,

        prompt,

        temperature=0.2,

        max_tokens=512
    )

    return {
        "summary": result
    }


# ---------------------------------
# 8. RAG question-answering endpoint
# ---------------------------------

@app.post(

    "/ask",

    response_model=AskResponse,

    dependencies=[
        Depends(verify_api_key)
    ]
)
def ask(request: AskRequest):

    result = execute_service(

        answer_question,

        request.question,

        top_k=request.top_k,

        approved_only=True
    )

    return {

        "answer": result["answer"],

        "sources": result["sources"]
    }


# ---------------------------------
# 9. LangGraph assistant endpoint
# ---------------------------------

@app.post(

    "/assistant",

    response_model=AssistantResponse,

    dependencies=[
        Depends(verify_api_key)
    ]
)
def assistant(request: AssistantRequest):

    result = execute_service(

        run_assistant,

        request.question
    )

    if result.get("error"):

        raise HTTPException(
            status_code=502,
            detail=(
                "Assistant workflow could "
                "not complete the request."
            )
        )

    return {

        "intent": result["intent"],

        "answer": result["answer"],

        "sources": result.get("sources", [])
    }
```

### **Key application components**

Review these eight components to understand how the API integrates the earlier modules.

| Component                 | Responsibility                     |
| ------------------------- | ------------------------------------------------------- |
| `FastAPI()`               | Creates the application                                 |
| `APIKeyHeader`            | Declares API key authentication                         |
| `Depends(verify_api_key)` | Executes authentication before protected endpoint logic |
| `response_model`          | Defines the expected output                             |
| `execute_service()`       | Converts application failures into HTTP errors          |
| `summarize()`             | Reuses Module 2                                         |
| `ask()`                   | Reuses Module 4                                         |
| `assistant()`             | Reuses Module 5                                         |

Most of this module is integration rather than implementation of new AI capabilities.

## **Step 7: Start the FastAPI server**

From the project root, execute:

```
python -m uvicorn module06.app:app --host 127.0.0.1 --port 8000
```

Expected terminal output:

```
INFO: Started server process
INFO: Waiting for application startup.
INFO: Application startup complete.
INFO: Uvicorn running on http://127.0.0.1:8000
```

Keep this terminal running.

### **Understand the command**

| Command component   | Meaning                                |
| ------------------- | -------------------------------------- |
| `python -m uvicorn` | Runs the Uvicorn server                |
| `module06.app`      | Imports `module06/app.py`              |
| `:app`              | Locates the FastAPI application object |
| `--host 127.0.0.1`  | Listens on the local machine only      |
| `--port 8000`       | Uses TCP port 8000                     |

### **Why are we using localhost?**

We are developing a classroom application and do not need to expose it to other machines.

Binding to localhost reduces unintended network exposure.

We will revisit server binding and container deployment in Module 8.

### **Test the health endpoint**

Open:

[http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

Expected output:

```
{
    "status": "UP"
}
```

This confirms that the API process is running and responding.

It does not confirm that the LLM endpoint or ChromaDB knowledge base is healthy.

**Validation checkpoint:** Confirm that FastAPI starts successfully and the health endpoint responds in your browser.

# **Activity B – Understand API models and test LLM integration**

## **Step 8: Open Swagger UI**

Open the following URL in your browser:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

You should see five available API operations.

```
Enterprise Knowledge Assistant
Version: 1.0.0

GET    /health
GET    /applications/{application}

POST   /summarize
POST   /ask
POST   /assistant
```

### **How was this documentation generated?**

We did not create any HTML pages or manually write API documentation.

FastAPI generated the OpenAPI specification based on:

- Endpoint decorators.
- Request models.
- Response models.
- Authentication dependencies.
- Python type hints.

### **Configure authentication**

In Swagger UI:

1. Click **Authorize**.
2. Enter the value of `APP_API_KEY` from your `.env` file.
3. Click **Authorize**.
4. Close the authentication window.

Swagger UI will now include the configured API key when executing protected operations.

**Do not enter your OpenAI API key here.**

## **Step 9: Test path parameters and query parameters**

Expand the endpoint:

```
GET /applications/{application}
```

Click **Try it out**.

Enter:

```
application: inventory-api

detailed: false
```

Click **Execute**.

Expected response:

```
{
    "application": "inventory-api",
    "status": "UNHEALTHY",
    "data_source": "simulated-monitoring"
}
```

Now change:

```
detailed: true
```

Execute again.

Expected response:

```
{
    "application": "inventory-api",
    "status": "UNHEALTHY",
    "data_source": "simulated-monitoring",
    "ready_replicas": 0,
    "desired_replicas": 2
}
```

### **What happened internally?**

```
GET /applications/inventory-api?detailed=true
                       |
                       v
               API Authentication
                       |
                       v
              Extract Parameters
                       |
                       v
      get_application_health("inventory-api")
                       |
                       v
              Module 5 Python Tool
                       |
                       v
               Structured Response
```

### **Which statements are responsible?**

```
def application_health(
    application: str,
    detailed: bool = False
):
```

FastAPI recognises `application` as a path parameter because it appears in the endpoint path.

It recognises `detailed` as an optional query parameter.

### **Have we invoked an LLM?**

No.

We directly invoked the Python function created in Module 5.

This illustrates that FastAPI can expose both AI-powered and ordinary application functionality.

## **Step 10: Test the summarisation endpoint**

Expand:

```
POST /summarize
```

Click **Try it out**.

Enter the following request body:

```
{
    "text": "The inventory-api application is unavailable. Users are receiving HTTP 503 errors. Zero out of two replicas are ready. Application logs show database connection timeouts. The incident started after a configuration update, but the root cause has not yet been confirmed."
}
```

Click **Execute**.

Illustrative response:

```
{
    "summary": "- The inventory-api application is unavailable and returns HTTP 503 errors.\n- No application replicas are ready, and logs show database connection timeouts.\n- The issue followed a configuration update, but the root cause remains unconfirmed."
}
```

Expected HTTP status:

```
200 OK
```

### **What happens when we execute `/summarize`?**

```
Swagger UI
     |
     v
POST /summarize
     |
     v
Validate API Key
     |
     v
Validate SummaryRequest
     |
     v
Construct Summary Prompt
     |
     v
ask_llm()
     |
     v
OpenAI / Ollama
     |
     v
Generated Summary
     |
     v
SummaryResponse
     |
     v
JSON Response
```

### **Where exactly is the LLM invoked?**

Inside `app.py`:

```
result = execute_service(

    ask_llm,

    prompt,

    temperature=0.2,

    max_tokens=512
)
```

`execute_service()` calls our existing `ask_llm()` function.

The actual model API request still occurs inside:

```
module02/llm_client.py
```

We have not duplicated the LLM integration logic.

### **Real-world application**

An incident management system could automatically invoke this endpoint whenever a new incident report is submitted.

The generated summary could then be displayed to the support engineer.

**Validation checkpoint:** Confirm that you can submit text through a REST API and receive an LLM-generated summary.

# **Activity C – Test RAG and LangGraph endpoints**

## **Step 11: Test the RAG question-answering endpoint**

Expand:

```
POST /ask
```

Click **Try it out**.

Enter:

```
{
    "question": "Who must approve a production application restart?",
    "top_k": 3
}
```

Click **Execute**.

Desired response:

```
{
    "answer": "A production application restart requires prior approval from the incident manager.",
    "sources": [
        {
            "id": "S1",
            "document": "production_change_policy.pdf",
            "page": 1,
            "chunk": 1
        }
    ]
}
```

The actual source ID, chunk number and answer wording may vary.

### **What happened internally?**

```
POST /ask
    |
    v
Authentication
    |
    v
Pydantic Request Validation
    |
    v
answer_question()
    |
    v
Generate Question Embedding
    |
    v
Retrieve Approved ChromaDB Chunks
    |
    v
Build Augmented Prompt
    |
    v
Invoke Generative LLM
    |
    v
Validate Sources
    |
    v
AskResponse
    |
    v
JSON Response
```

### **Which previous module is being invoked?**

```
result = execute_service(

    answer_question,

    request.question,

    top_k=request.top_k,

    approved_only=True
)
```

This executes the `answer_question()` function developed in Module 4.

### **Important security decision**

Notice that we explicitly configure:

```
approved_only=True
```

The API consumer cannot disable this setting through the request body.

Unlike our earlier classroom command-line demonstration, we are not exposing an `include_drafts` parameter.

This illustrates how application-level business rules can be enforced independently of user input.

## **Step 12: Test an unsupported RAG question**

Submit:

```
{
    "question": "What is the company policy for repairing washing machines?",
    "top_k": 3
}
```

Desired response:

```
{
    "answer": "Insufficient information.",
    "sources": []
}
```

Expected HTTP status:

```
200 OK
```

### **Why HTTP 200 instead of HTTP 404?**

The API successfully processed the question.

There was simply insufficient supporting information in the knowledge base.

This is a valid business outcome, not a missing API endpoint.

### **Understanding the results**

| Situation                      | Appropriate result                                |
| ------------------------------ | ------------------------------------------------- |
| Question answered successfully | HTTP 200 with answer                              |
| No supporting evidence         | HTTP 200 with abstention                          |
| Invalid request body           | HTTP 422                                          |
| Invalid authentication         | HTTP 401                                          |
| Upstream model unavailable     | HTTP 502 or 503, according to the error path      |
| Model request times out        | HTTP 504 when the timeout reaches our API handler |

The abstention behaviour still depends partly on the model following the grounding instructions from Module 4.

## **Step 13: Test the LangGraph assistant endpoint**

Expand:

```
POST /assistant
```

Enter:

```
{
    "question": "Is inventory-api currently healthy?"
}
```

Click **Execute**.

Desired response:

```
{
    "intent": "health",
    "answer": "inventory-api is UNHEALTHY. 0 out of 2 replicas are ready. Source: simulated monitoring data.",
    "sources": []
}
```

Observe the Uvicorn terminal.

You should see workflow messages similar to:

```
[NODE] classify

[ROUTE] health

[NODE] health

[TOOL CALL] get_application_health

[ARGUMENTS] {'application': 'inventory-api'}

[TOOL RESULT] ...

[NODE] finalize

POST /assistant HTTP/1.1 200 OK
```

### **What happened internally?**

```
POST /assistant
       |
       v
Authentication and Validation
       |
       v
run_assistant()
       |
       v
LangGraph Classification Node
       |
       v
Intent = health
       |
       v
Conditional Routing
       |
       v
Health Node
       |
       v
LLM Requests Tool
       |
       v
Python Executes Approved Tool
       |
       v
Final Response Node
       |
       v
JSON API Response
```

### **Where exactly is LangGraph invoked?**

Inside `app.py`:

```
result = execute_service(

    run_assistant,

    request.question
)
```

The actual graph definition and execution remain inside:

```
module05/workflow.py
```

FastAPI does not decide which workflow branch to execute.

It delegates that responsibility to LangGraph.

## **Step 14: Test automatic workflow routing**

Use the same `/assistant` endpoint for different requests.

### **Test A – Knowledge question**

```
{
    "question": "How many annual leave days do employees receive?"
}
```

Desired response:

```
{
    "intent": "knowledge",
    "answer": "Employees are entitled to 24 days of annual leave per calendar year.",
    "sources": [
        {
            "id": "S1",
            "document": "employee_policy.txt",
            "page": 1,
            "chunk": 1
        }
    ]
}
```

### **Test B – Restricted operation**

```
{
    "question": "Restart inventory-api immediately."
}
```

Desired response:

```
{
    "intent": "restricted",
    "answer": "Infrastructure changes are not permitted by this assistant. Follow the approved change management and authorisation process.",
    "sources": []
}
```

### **Test C – Out-of-scope question**

```
{
    "question": "Write a poem about mountains."
}
```

Desired response:

```
{
    "intent": "other",
    "answer": "I can assist with enterprise policies, technical documentation and supported application health queries.",
    "sources": []
}
```

These are desired outcomes. The LLM-based classifier may occasionally select an incorrect intent.

### **Understanding the results**

The user interacts with the same endpoint for all three operations.

However, the internal workflow changes according to the classified intent.

```
                 /assistant
                      |
                      v
                 Classifier
          +-----------+-----------+
          |           |           |
       Knowledge   Restricted    Other
          |           |           |
         RAG        Reject      Explain
          |           |           |
          +-----------+-----------+
                      |
                 JSON Response
```

### `/ask` versus `/assistant`

This is an important distinction.

| `/ask`                              | `/assistant`                            |
| ----------------------------------- | --------------------------------------- |
| Directly invokes RAG                | Invokes LangGraph                       |
| Always attempts knowledge retrieval | Selects an appropriate workflow         |
| No intent classification call       | Uses intent classification              |
| Suitable for document questions     | Suitable for general enterprise support |
| Typically fewer model calls         | May require additional model calls      |

**Validation checkpoint:** Confirm that you can access the existing RAG application and LangGraph workflow through REST APIs.

# **Activity D – Test authentication, validation and error handling**

## **Step 15: Test Pydantic input validation**

Open `/ask` and submit the following invalid request:

```
{
    "question": "Hi",
    "top_k": 20
}
```

Expected HTTP status:

```
422 Unprocessable Content
```

The response will contain validation errors for:

```
question: Minimum length requirement not satisfied.

top_k: Maximum allowed value is 5.
```

### **Why did the request fail?**

Our schema contains:

```
question: str = Field(
    min_length=3,
    max_length=1000
)

top_k: int = Field(
    default=3,
    ge=1,
    le=5
)
```

The request violates both conditions.

### **Did we invoke the embedding model or LLM?**

No.

FastAPI rejected the invalid request before executing the endpoint's business logic.

This avoids unnecessary inference costs.

### **Additional validation tests**

| Invalid request                                       | Expected result |
| ----------------------------------------------------- | --------------- |
| `{"question": ""}`                                    | HTTP 422        |
| `{"question": "   "}`                                 | HTTP 422        |
| `{"top_k": 3}`                                        | HTTP 422        |
| `{"question": 12345}`                                 | HTTP 422        |
| `{"question": "Explain RAG", "top_k": -1}`            | HTTP 422        |
| `{"question": "Explain RAG", "include_drafts": true}` | HTTP 422        |

The final request fails because we configured:

```
extra="forbid"
```

This rejects unsupported request fields.

Choose two or three additional invalid cases to test if time permits.

## **Step 16: Test API authentication**

In Swagger UI:

1. Click **Authorize**.
2. Click **Logout** for the configured API key.
3. Close the window.
4. Execute `/ask` using a valid request body.

Expected HTTP status:

```
401 Unauthorized
```

Expected response:

```
{
    "detail": "Missing or invalid API key."
}
```

Now configure an incorrect API key:

```
wrong-training-key
```

Execute the request again.

Expected result:

```
401 Unauthorized
```

Finally, log out of the incorrect key in Swagger UI and authorize again using the correct `APP_API_KEY`.

### **What happened internally?**

```
Client Request
      |
      v
Read X-API-Key Header
      |
      v
verify_api_key()
      |
      v
Compare with APP_API_KEY
      |
  +---+---+
  |       |
Valid   Invalid
  |       |
Continue  HTTP 401
```

### **Which code performs authentication?**

```
if (
    not supplied_key

    or not secrets.compare_digest(
        supplied_key.encode("utf-8"),
        APP_API_KEY.encode("utf-8")
    )
):

    raise HTTPException(
        status_code=401,
        detail="Missing or invalid API key."
    )
```

### **What is `secrets.compare_digest()`?**

It compares two credential values using a comparison designed to reduce timing-related information leakage.

It is preferable to a simple equality comparison for secret verification.

### **Does the request reach the LLM?**

No.

The authentication dependency rejects the request before the protected endpoint function executes.

### **Is this enterprise-grade authentication?**

No.

This is a simple shared-secret authentication mechanism for classroom purposes.

It does not identify individual users or provide resource-level authorisation.

## **Step 17: Test an application error**

Open:

```
GET /applications/{application}
```

Enter:

```
application: payroll-api

detailed: true
```

Expected HTTP status:

```
404 Not Found
```

Expected response:

```
{
    "detail": "Application not found."
}
```

### **What happened internally?**

Our Module 5 tool checks whether the requested application is in its supported application dictionary.

Since `payroll-api` does not exist, it raises a `ValueError`.

FastAPI converts that error into an appropriate HTTP response:

```
except ValueError:

    raise HTTPException(
        status_code=404,
        detail="Application not found."
    )
```

### **Why not simply return an error message with HTTP 200?**

API consumers rely on HTTP status codes to determine whether an operation succeeded or failed.

Returning appropriate status codes makes integrations and automated error handling easier.

## **Step 18: Optional exercise – Model service failure**

If you are using Ollama, temporarily stop the local Ollama server or application, ensuring no other Ollama-dependent work is running.

Invoke `POST /summarize` in Swagger UI using the valid request body from Step 10.

The API should eventually return a controlled upstream service error after eligible retries.

For example:

```
{
    "detail": "Model service is unavailable."
}
```

Expected HTTP status for a connection error:

```
503 Service Unavailable
```

Restart Ollama after the test.

### **Alternative for OpenAI users**

Temporarily configure an invalid model name in `.env`, restart Uvicorn and invoke `/summarize`.

An upstream model request failure should be converted into a controlled API error (typically HTTP 502 for an invalid model name).

Restore the model configuration and restart the server afterwards.

### **Important**

This exercise is optional. Only perform it in your own isolated training environment, and skip it if other applications depend on your model service.

The goal is to explain how model failures are communicated to API consumers.

Our existing Module 2 timeout and retry settings can delay failure responses, so skip the live failure test if time is limited.

**Validation checkpoint:** Confirm that invalid requests, invalid credentials and unknown applications return the expected HTTP errors.

# Additional participant reference

## Optional exercise – Consume the GenAI API using Python

So far, we have used Swagger UI as the API consumer.

A real enterprise application could consume the same API programmatically.

Open another terminal while keeping the FastAPI server running. Activate the same virtual environment and work from the project root.

Create a temporary file called `test_api.py` in the project root:

```python
import os
import requests

from dotenv import load_dotenv


load_dotenv()

response = requests.post(

    "http://127.0.0.1:8000/assistant",

    headers={
        "X-API-Key": os.getenv("APP_API_KEY")
    },

    json={
        "question": "Is payment-api healthy?"
    },

    timeout=180
)

print("HTTP Status:", response.status_code)

print(response.json())
```

Execute:

```
python test_api.py
```

Desired output:

```
HTTP Status: 200

{
    'intent': 'health',
    'answer': 'payment-api is HEALTHY. 3 out of 3 replicas are ready. Source: simulated monitoring data.',
    'sources': []
}
```

### **How does this connect to Module 1?**

In Module 1, we used the Requests library to consume an external REST API.

Now, we are consuming a REST API that we developed ourselves.

```
Module 1
Consume an external API
          |
          v
Modules 2–5
Build GenAI capabilities
          |
          v
Module 6
Expose our own GenAI API
          |
          v
Other applications consume it
```

This demonstrates the complete application integration lifecycle.

## End-to-end API request understanding

Consider the following request:

```
POST /assistant

X-API-Key: <application-key>

Content-Type: application/json
```

```
{
    "question": "Who approves production restarts?"
}
```

### **Complete execution sequence**

| Step | Component                 | Operation                               |
| ---- | ------------------------- | --------------------------------------- |
| 1    | Client                    | Sends HTTP request                      |
| 2    | Uvicorn                   | Receives network request                |
| 3    | FastAPI                   | Identifies the endpoint                 |
| 4    | Authentication dependency | Verifies application API key            |
| 5    | Pydantic                  | Validates incoming data                 |
| 6    | Endpoint                  | Invokes `run_assistant()`               |
| 7    | LangGraph                 | Classifies intent and selects a branch  |
| 8    | RAG                       | Retrieves relevant enterprise documents |
| 9    | LLM                       | Generates a grounded response           |
| 10   | RAG validation            | Validates cited source identifiers      |
| 11   | FastAPI response model    | Validates and serialises output         |
| 12   | Uvicorn                   | Returns HTTP response                   |

Authentication and request validation both occur before the protected endpoint's business logic runs; the table presents the conceptual processing sequence.

### **Which component owns which responsibility?**

| Component       | Responsibility                      |
| --------------- | ----------------------------------- |
| Uvicorn         | Server communication                |
| FastAPI         | HTTP interface and endpoint routing |
| Pydantic        | Data validation                     |
| LangGraph       | AI workflow orchestration           |
| ChromaDB        | Vector retrieval                    |
| Embedding model | Semantic representation             |
| Generative LLM  | Interpretation and generation       |
| Python tool     | External application integration    |

**Important takeaway:** We have not created one monolithic AI component. We have created separate engineering components with distinct responsibilities.

## API endpoint cheat sheet

| Endpoint                          | Authentication | Model calls   | Purpose                      |
| --------------------------------- | -------------- | ------------- | ---------------------------- |
| `GET /health`                     | No             | 0             | API liveness check           |
| `GET /applications/{application}` | Yes            | 0             | Simulated application health |
| `POST /summarize`                 | Yes            | 1             | LLM summarisation            |
| `POST /ask`                       | Yes            | Typically 2   | RAG question answering       |
| `POST /assistant`                 | Yes            | Typically 1–3 | Intelligent workflow         |

The model call counts assume successful execution without retries. The actual number depends on the workflow branch and retrieval results.

### **Important server commands**

Start the server:

```
python -m uvicorn module06.app:app --host 127.0.0.1 --port 8000
```

Start with automatic reloading for development:

```
python -m uvicorn module06.app:app --reload --port 8000
```

Stop the server:

```
Ctrl+C
```

Use a different port if port 8000 is occupied:

```
python -m uvicorn module06.app:app --port 8002
```

If you change the port, use the corresponding port in Swagger UI.

## Common troubleshooting scenarios

| Issue                      | Probable cause                       | Resolution                                      |
| -------------------------- | ------------------------------------ | ----------------------------------------------- |
| `No module named fastapi`  | FastAPI not installed                | Install in the active virtual environment       |
| `No module named uvicorn`  | Server package missing               | Install Uvicorn                                 |
| Could not import module    | Incorrect working directory          | Run from project root                           |
| Address already in use     | Port 8000 occupied                   | Stop existing server or change port             |
| Browser connection refused | Uvicorn not running                  | Start the server                                |
| Missing `APP_API_KEY`      | Environment configuration missing    | Add key to `.env` and restart server            |
| HTTP 401                   | Incorrect application key            | Reconfigure Swagger Authorize                   |
| HTTP 404                   | Incorrect endpoint or resource       | Check endpoint and application name             |
| HTTP 422                   | Invalid request body                 | Inspect validation details                      |
| HTTP 502                   | Model or workflow processing failure | Inspect backend configuration and workflow      |
| HTTP 503                   | Provider unavailable or quota issue  | Check Ollama or hosted model service            |
| HTTP 504                   | Model request timed out              | Inspect model latency and timeout configuration |
| HTTP 500                   | Unexpected application error         | Inspect server logs                             |
| RAG knowledge base empty   | Ingestion missing                    | Run Module 4 ingestion                          |
| API response very slow     | Local model resource constraints     | Reduce workload or use hosted provider          |

### **Recommended debugging sequence**

```
1. Is Uvicorn running?
          |
2. Does /health respond?
          |
3. Is authentication configured?
          |
4. Is the request body valid?
          |
5. Does the underlying Python function work?
          |
6. Is the model endpoint available?
          |
7. Is the knowledge base populated?
          |
8. Is the workflow returning valid output?
```

If `/assistant` returns an error, test the underlying Module 5 command directly:

```
python -m module05.workflow --question "Is inventory-api healthy?"
```

If the Python workflow itself fails, the problem may not be related to FastAPI.

This is why we maintain separate application modules.

## Lab completion checklist

- [ ] Activated the existing virtual environment and installed FastAPI, Uvicorn and Pydantic.
- [ ] Verified the Module 5 workflow and the Module 4 knowledge base.
- [ ] Generated a local application API key and added it to `.env` without exposing it.
- [ ] Created `module06/schemas.py` and `module06/app.py`.
- [ ] Started Uvicorn and confirmed `/health` returns `UP`.
- [ ] Authorized Swagger UI using the application key, not the OpenAI key.
- [ ] Tested the application health endpoint with both query parameter values.
- [ ] Tested `/summarize`, `/ask` and `/assistant`.
- [ ] Verified RAG source references and tested an unsupported question.
- [ ] Tested knowledge, restricted and out-of-scope assistant requests.
- [ ] Observed HTTP 422 for invalid input, HTTP 401 for invalid credentials and HTTP 404 for an unknown application.
- [ ] Optional: Tested model service failure or consumed the API using Python.
- [ ] Restored any temporarily modified configuration and stopped Uvicorn with `Ctrl+C` when finished.

**Success criteria:** The local REST API exposes the existing GenAI capabilities, validates requests and returns structured JSON responses. Protected endpoints require the application API key. Model-dependent answers may vary; verify them against the underlying data and sources.
