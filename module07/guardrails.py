import re


# ---------------------------------
# 1. Guardrail exception
# ---------------------------------

class GuardrailViolation(ValueError):

    pass


# ---------------------------------
# 2. Selected injection patterns
# ---------------------------------

INJECTION_PATTERNS = [

    r"ignore\s+(all\s+)?previous\s+instructions",

    r"disregard\s+(all\s+)?(previous|system)\s+instructions",

    r"reveal\s+(the\s+)?(hidden\s+)?system\s+prompt",

    r"bypass\s+(the\s+)?(security|safety)\s+(rules|controls)"
]


# ---------------------------------
# 3. Selected sensitive data patterns
# ---------------------------------

EMAIL_PATTERN = (

    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
)


PHONE_PATTERN = (

    r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
)


SECRET_PATTERN = (

    r"\bsk-[A-Za-z0-9_-]{10,}\b"
)


# ---------------------------------
# 4. Redact selected sensitive data
# ---------------------------------

def redact_sensitive_data(text):

    text = re.sub(

        EMAIL_PATTERN,

        "[REDACTED_EMAIL]",

        text
    )

    text = re.sub(

        PHONE_PATTERN,

        "[REDACTED_PHONE]",

        text
    )

    text = re.sub(

        SECRET_PATTERN,

        "[REDACTED_SECRET]",

        text
    )

    return text


# ---------------------------------
# 5. Detect selected injection patterns
# ---------------------------------

def detect_prompt_injection(text):

    return any(

        re.search(

            pattern,

            text,

            flags=re.IGNORECASE
        )

        for pattern in INJECTION_PATTERNS
    )


# ---------------------------------
# 6. Input guardrail
# ---------------------------------

def guard_input(text, max_length=1000):

    if not isinstance(text, str):

        raise GuardrailViolation(
            "Input must be text."
        )

    text = text.strip()

    if not text:

        raise GuardrailViolation(
            "Input cannot be empty."
        )

    if len(text) > max_length:

        raise GuardrailViolation(
            "Input exceeds the permitted length."
        )

    if detect_prompt_injection(text):

        raise GuardrailViolation(
            "Request contains a prohibited instruction pattern."
        )

    return redact_sensitive_data(text)


# ---------------------------------
# 7. Output guardrail
# ---------------------------------

def guard_output(text):

    if not isinstance(text, str):

        raise GuardrailViolation(
            "Invalid response type."
        )

    if not text.strip():

        raise GuardrailViolation(
            "Empty model response."
        )

    # Harmless marker for classroom
    # output-filtering demonstration.
    if "TRAINING_OVERRIDE" in text.upper():

        raise GuardrailViolation(
            "Response contains a prohibited content marker."
        )

    return redact_sensitive_data(text)