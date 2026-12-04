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