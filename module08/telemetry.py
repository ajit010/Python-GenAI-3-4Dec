import json
import os
import time
import uuid
import logging

from datetime import datetime, timezone
from contextvars import ContextVar


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(message)s"
)

logger = logging.getLogger("genai.telemetry")


request_id_var = ContextVar(
    "request_id",
    default="-"
)


def log_event(event, **fields):

    record = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "event": event,

        "request_id": request_id_var.get(),

        "app_version": os.getenv(
            "APP_VERSION", "1.0.0"
        ),

        "prompt_version": os.getenv(
            "PROMPT_VERSION", "rag-v1"
        ),

        "knowledge_version": os.getenv(
            "KNOWLEDGE_VERSION", "kb-v1"
        ),

        "guardrail_version": os.getenv(
            "GUARDRAIL_VERSION", "guardrails-v1"
        ),

        **fields
    }

    logger.info(
        json.dumps(record)
    )


def measured_call(
    operation,
    model,
    function,
    **kwargs
):

    start = time.perf_counter()

    operation_id = uuid.uuid4().hex[:12]

    try:

        response = function(**kwargs)

    except Exception as error:

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        log_event(

            "model_call_failed",

            operation=operation,

            operation_id=operation_id,

            model=model,

            latency_ms=round(latency_ms, 2),

            error_type=type(error).__name__
        )

        raise

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    usage = getattr(
        response,
        "usage",
        None
    )

    log_event(

        "model_call_completed",

        operation=operation,

        operation_id=operation_id,

        model=model,

        latency_ms=round(latency_ms, 2),

        input_tokens=getattr(
            usage,
            "prompt_tokens",
            None
        ),

        output_tokens=getattr(
            usage,
            "completion_tokens",
            None
        ),

        total_tokens=getattr(
            usage,
            "total_tokens",
            None
        )
    )

    return response