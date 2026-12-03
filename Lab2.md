# Lab 2 – Build an Intelligent IT Incident Analysis Assistant

**Duration:** 45 minutes

**Difficulty:** Beginner to intermediate

**Cost:** Free using local Ollama, usage-based with OpenAI.

**Additional infrastructure:** None.

**Prerequisites:** Complete Lab 1, activate its Python virtual environment and have access to either an authorised OpenAI API key with available quota or a running local Ollama installation. The 45-minute estimate assumes provider setup is complete.

### **Business scenario**

An enterprise IT support team receives hundreds of incident reports every day.

The support team wants an intelligent application that can:

- Summarise incidents.
- Answer questions about reported incidents.
- Identify incident categories.
- Determine priority using defined business rules.
- Recommend appropriate investigation steps.
- Return structured JSON for integration with other systems.

We will build this application using Python and an LLM.

### **Lab architecture**

```text
Synthetic Incident Report
                |
                v
          Python Application
                |
                v
           Prompt Template
                |
                v
           LLM API Client
            /          \
           v            v
       OpenAI         Ollama
            \          /
                v
          Model Response
                |
                v
      JSON Processing / Validation
                |
                v
        Incident Analysis Result
```

### **Lab activities and time allocation**

| Activity  | Task                                        | Duration   |
| --------- | ------------------------------------------- | ---------- |
| A         | Configure and invoke the LLM                | 8 min      |
| B         | Summarisation, Q&A and prompting techniques | 15 min     |
| C         | Model parameters and structured JSON        | 15 min     |
| D         | Error handling and retry mechanisms         | 7 min      |
| **Total** |                                             | **45 min** |

To keep this lab achievable, we will create only three Python files and reuse them across all activities.

# **Activity A – Configure and invoke the LLM**

## **Step 1: Verify the environment**

Open the same project created in Module 1.

```text
python-genai-engineering/
```

Activate the existing virtual environment.

**Windows PowerShell:**

```bash
.\.venv\Scripts\Activate.ps1
```

**Windows Git Bash:**

```bash
source .venv/Scripts/activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install the OpenAI SDK:

```bash
python -m pip install openai
```

In Lab 1, you installed `requests` and `python-dotenv` in Module 1.

## **Step 2: Verify model configuration**

Reuse the `.env` file created in Module 1.

### **Option A – OpenAI**

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_actual_api_key
```

If you choose OpenAI, you need an appropriately authorised project API key and available credits.

### **Option B – Ollama (free)**

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
```

Verify that the local model has already been downloaded:

```bash
ollama list
```

If not available:

```bash
ollama pull qwen3:4b
```

The local Ollama endpoint accepts the OpenAI-compatible SDK with a placeholder credential. 

**Prerequisite:** If using Ollama, install and start Ollama and download the model before beginning. Model download time is not included in the 45-minute lab estimate.

## **Step 3: Create the Module 2 directory**

```bash
mkdir module02
```

The project structure will now look like:

```text
python-genai-engineering/
|
|-- .venv/
|-- .env
|-- .env.example
|-- .gitignore
|
|-- module01/
|   |-- api_client.py
|   |-- check_config.py
|
|-- module02/
|   |-- llm_client.py
|   |-- prompts.py
|   |-- lab.py
```

## **Step 4: Create the reusable LLM client**

Create `module02/llm_client.py` and copy the following code into it (or use the supplied starter file, if available):

```python
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
MODEL = os.getenv("LLM_MODEL")
BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")

if not all([MODEL, BASE_URL, API_KEY]):
    raise ValueError("Missing LLM configuration.")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0,
    max_retries=2
)

def ask_llm(
    prompt,
    system="You are a helpful IT support assistant.",
    temperature=0.3,
    max_tokens=512,
    json_mode=False
):

    messages = [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Reduce reasoning overhead for local Qwen3.
    if PROVIDER == "ollama" and "qwen3" in MODEL:
        messages[1]["content"] += "\n/no_think"

    parameters = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature
    }

    # Provider-specific output token parameter.
    if PROVIDER == "ollama":
        parameters["max_tokens"] = max_tokens
    else:
        parameters["max_completion_tokens"] = max_tokens

    if json_mode:
        parameters["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(
        **parameters
    )

    choice = response.choices[0]

    if response.usage:
        print(
            "\n[Token usage]",
            response.usage.total_tokens
        )

    print("[Finish reason]", choice.finish_reason)

    if getattr(choice.message, "refusal", None):
        raise ValueError("Model refused the request.")

    content = choice.message.content

    if not content:
        raise ValueError("Model returned no final text.")

    if choice.finish_reason != "stop":
        print("WARNING: Response may be incomplete.")

        if json_mode:
            raise ValueError("Incomplete structured response.")

    return content
```

### **Why are we creating a separate `llm_client.py`?**

This file centralises the model integration logic.

Every future application can call:

```text
ask_llm("Your question")
```

Instead of repeatedly creating model clients and configuring API credentials.

We can reuse this function in our RAG application in Module 4 and extend it for LangGraph in Module 5.

### **Important code explanation**

| Code             | Responsibility                       |
| ---------------- | ------------------------------------ |
| `load_dotenv()`  | Loads provider configuration         |
| `OpenAI()`       | Creates the OpenAI-compatible client |
| `BASE_URL`       | Determines where the request is sent |
| `MODEL`          | Determines which model is invoked    |
| `max_retries=2`  | Enables bounded SDK retries          |
| `messages`       | Constructs model input               |
| `temperature`    | Controls sampling behaviour          |
| `max_tokens`     | Controls output budget               |
| `json_mode`      | Enables JSON response mode           |
| `response.usage` | Exposes token usage when available   |
| `finish_reason`  | Indicates why generation stopped     |

The `/no_think` instruction is intended to reduce Qwen3 reasoning overhead. Its effectiveness can vary with the installed model and template. Ollama's native API also provides model-specific thinking controls. 

## **Step 5: Test the first LLM request**

From the project root, run:

```bash
python -c "from module02.llm_client import ask_llm; print(ask_llm('Explain Generative AI in two sentences.'))"
```

Illustrative output:

```text
[Token usage] 82
[Finish reason] stop

Generative AI is a type of artificial intelligence
that creates content based on learned patterns.

It can generate text, images, code and other forms
of information.
```

The actual response and token count will vary.

### **What happened internally?**

```text
Python command
      |
Imports ask_llm()
      |
Loads .env configuration
      |
Creates API request
      |
OpenAI or Ollama model
      |
Extracts generated response
      |
Prints response
```

**Validation checkpoint:** You successfully receive a response from their configured LLM without changing the Python application logic.

# **Activity B – Summarisation, Q&A and prompting techniques**

## **Step 6: Create reusable prompt templates**

Create `module02/prompts.py` and copy the following code into it (or use the supplied starter file, if available):

```python
INCIDENT = """
Incident ID: INC-101
Application: inventory-api

Users are unable to access the inventory portal.

The application returns HTTP 503 errors.
Only 0 out of 2 application replicas are ready.
Application logs show database connection timeout.

The problem started after a configuration update.
The root cause has not yet been confirmed.
No recovery action has been performed.
"""

SUMMARY_PROMPT = """
Summarize the following incident in three bullet points.

Use only the available information.

Incident:
{incident}
"""

QA_PROMPT = """
Answer the question using only the incident report.

If information is unavailable, say:
"Insufficient information."

Incident:
{incident}

Question:
{question}
"""

ZERO_SHOT_PROMPT = """
Classify the incident into one category:

NETWORK, DATABASE, AUTHENTICATION,
APPLICATION, UNKNOWN

Return only the category.

Incident:
{incident}
"""

FEW_SHOT_PROMPT = """
Classify incidents into these categories:

NETWORK, DATABASE, AUTHENTICATION,
APPLICATION, UNKNOWN

Examples:

Incident: Employees cannot connect to VPN.
Category: NETWORK

Incident: Database connection repeatedly times out.
Category: DATABASE

Incident: Users receive invalid password errors.
Category: AUTHENTICATION

Incident: Application crashes due to a code error.
Category: APPLICATION

Incident: Application is unavailable with no evidence.
Category: UNKNOWN

Now classify:

Incident:
{incident}

Return only the category.
"""

ANALYSIS_PROMPT = """
Analyze the following incident.

Incident:
{incident}

Use only available evidence.

Priority rules:
- HIGH: Production application unavailable.
- MEDIUM: Application degraded but available.
- LOW: Minor issue without service disruption.

Return a JSON object containing:

category: NETWORK, DATABASE, AUTHENTICATION,
          APPLICATION or UNKNOWN
priority: HIGH, MEDIUM or LOW
summary: A short incident summary
next_action: One recommended investigation step

Category should represent the area indicated by
the available evidence, not a confirmed root cause.

Do not invent information.
Do not recommend infrastructure changes.
Return only JSON.
"""
```

### **Why are we using a synthetic incident report?**

The external API used in Module 1 provides sample task descriptions rather than detailed enterprise incident reports.

Using a richer synthetic report here allows you to experiment with summarisation, classification, evidence and business rules.

Later modules will introduce actual document retrieval and tool integration.

## **Step 7: Create the main lab application**

Create `module02/lab.py` and copy the following code into it (or use the supplied starter file, if available):

```python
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
```

## **Step 8: Perform incident summarisation**

Run:

```bash
python module02/lab.py summary
```

Possible output:

```text
=== MODEL RESPONSE ===

- The inventory-api application is unavailable
  and returns HTTP 503 errors.

- No application replicas are ready, and logs
  indicate database connection timeouts.

- The issue started after a configuration update;
  the root cause remains unconfirmed.
```

### **What happened when we executed the command?**

```text
lab.py summary
      |
Select SUMMARY_PROMPT
      |
Insert INCIDENT into template
      |
Call ask_llm()
      |
Send request to model
      |
Generate summary
      |
Display response
```

The following code inserts the incident into the prompt:

```python
prompt = SUMMARY_PROMPT.format(
    incident=INCIDENT
)
```

You are using a reusable template rather than writing a new prompt every time.

### **Real-world application**

An enterprise could automatically summarise hundreds of incidents and display concise summaries on an operations dashboard.

## **Step 9: Build question-answering functionality**

Run:

```bash
python module02/lab.py qa --question "What HTTP error is reported?"
```

Expected answer:

```text
HTTP 503.
```

Run another question:

```bash
python module02/lab.py qa --question "Has the root cause been confirmed?"
```

Expected answer:

```text
No, the root cause has not been confirmed.
```

Now ask a question whose answer is unavailable:

```bash
python module02/lab.py qa --question "Who performed the configuration update?"
```

Desired response:

```text
Insufficient information.
```

### **Understand the result**

**Why should the model not generate the name of an employee?**

Because the incident report does not contain that information.

We have instructed the model to answer only from the supplied context. This is a basic example of grounding.

However, the model may still fail to follow the instruction. Check the response instead of assuming it is correct.

This concept will become much more important when we implement RAG in Module 4.

## **Step 10: Experiment with zero-shot and few-shot prompting**

### **Zero-shot prompting**

```bash
python module02/lab.py zero
```

Possible output:

```text
DATABASE
```

### **Few-shot prompting**

```bash
python module02/lab.py few
```

Possible output:

```text
DATABASE
```

Both techniques may produce the same answer for this incident because the database-related evidence is relatively clear.

### **How can we demonstrate the difference?**

Modify the synthetic `INCIDENT` in `prompts.py` temporarily:

```python
INCIDENT = """
Users cannot log in to the application.

Authentication succeeds, but the application
crashes immediately after login.

Application logs show an unhandled exception.
"""
```

Execute the two commands again.

```bash
python module02/lab.py zero
python module02/lab.py few
```

Check whether the model correctly distinguishes an application failure from an authentication failure.

Few-shot prompting may improve classification consistency, but it does not guarantee a better result for every input.

Restore the original incident report before proceeding.

## **Step 11: Experiment with role-based prompting**

Run:

```bash
python module02/lab.py role
```

Illustrative output:

```text
Business Impact:
Users cannot access the inventory portal.

Available Evidence:
- HTTP 503 errors.
- No ready application replicas.
- Database connection timeout.
- Recent configuration update.

Recommended Investigation:
- Review the recent configuration changes.
- Verify database availability and connectivity.
- Examine application readiness failures.

Root Cause:
Not yet confirmed.
```

### **Understand the result**

Compare this output with the earlier summarisation response.

The summarisation prompt focuses on condensing information, whereas the incident manager role focuses on business impact, evidence and investigation.

**Validation checkpoint:** You understand how different prompt instructions can change the response without changing the underlying model.

# **Activity C – Model parameters and structured JSON**

## **Step 12: Experiment with temperature**

Run the same creative task with a low temperature.

```bash
python module02/lab.py creative --temperature 0.1
```

Possible output:

```text
1. IT Support Assistant
2. Enterprise Helpdesk AI
3. Incident Assistant
```

Run with a higher temperature.

```bash
python module02/lab.py creative --temperature 0.9
```

Possible output:

```text
1. ResolveIQ
2. InfraGuardian
3. TechNavigator
```

### **Understand the result**

The task is unchanged. Only the sampling temperature has changed.

Lower temperatures tend to favour more probable outputs, while higher temperatures can increase variation.

One pair of responses is not sufficient to statistically establish the effect. The objective is to understand the parameter and observe possible differences.

## **Step 13: Experiment with output token limits**

Run:

```bash
python module02/lab.py summary --max-tokens 30
```

You may observe a truncated response or a warning indicating incomplete generation.

```text
[Finish reason] length

WARNING: Response may be incomplete.
```

Now run:

```bash
python module02/lab.py summary --max-tokens 512
```

The model has a larger output budget and should have sufficient space to generate the requested summary.

### **Understand the result**

**What would happen if you requested a large JSON response with a very small output token limit?**

The model could return incomplete JSON, causing the downstream application to fail during parsing.

This is why we check the finish reason and handle invalid or incomplete responses.

For local reasoning models, a small token limit can sometimes result in no final answer because the generation budget is consumed before final text is produced.

## **Step 14: Generate structured JSON output**

Run:

```bash
python module02/lab.py json
```

Illustrative output:

```text
[Finish reason] stop

Validation: PASS

=== MODEL RESPONSE ===
```

```json
{
    "category": "DATABASE",
    "priority": "HIGH",
    "summary": "Inventory application unavailable with database connection timeouts.",
    "next_action": "Verify database connectivity and availability."
}
```

### **Why did the model return JSON?**

In `llm_client.py`, we have enabled:

```python
parameters["response_format"] = {
    "type": "json_object"
}
```

This requests JSON mode on compatible endpoints.

We have also instructed the model to generate specific fields.

```text
category
priority
summary
next_action
```

Local Ollama and OpenAI provide structured output capabilities, although supported features depend on the endpoint and model. 

### **What happens when we run JSON mode?**

```text
lab.py json
      |
Load ANALYSIS_PROMPT
      |
Insert incident information
      |
Enable JSON mode
      |
Send request to LLM
      |
Receive JSON text
      |
json.loads()
      |
Validate required fields and values
      |
Display structured response
```

## **Step 15: Understand the validator**

Look at this code:

```python
data = json.loads(text)
```

This converts the returned JSON string into Python data.

Next:

```python
if data["priority"] not in [
    "HIGH", "MEDIUM", "LOW"
]:
    raise ValueError("Invalid priority")
```

This verifies that the model returns an allowed priority value.

### **Why do we need validation if the API already supports JSON mode?**

Consider the following response:

```json
{
    "category": "DATABASE",
    "priority": "CRITICAL",
    "summary": "Database connection timeout",
    "next_action": "Restart the database"
}
```

This is syntactically valid JSON.

However, `CRITICAL` is not an allowed priority under our application requirements.

JSON mode requests valid JSON on compatible endpoints, but our Python validator checks additional structural requirements.

### **Important limitation of our validator**

Our current validator does not establish whether the incident analysis is factually correct.

For example, the model might return an incorrect but allowed priority. It might also recommend an inappropriate action.

We will introduce semantic evaluation and stronger guardrails in Module 7.

## **Step 16: Test the validator without consuming API credits**

Run this command from the project root:

```bash
python -c "import sys; sys.path.insert(0, 'module02'); from lab import validate_analysis; import json; print(validate_analysis(json.dumps({'category':'DATABASE','priority':'CRITICAL','summary':'Test','next_action':'Investigate'})))"
```

Expected result:

```text
ValueError: Invalid priority
```

No LLM request is made by this command.

This demonstrates that application validation works independently of the language model.

**Validation checkpoint:** You can generate JSON, parse it into Python data and reject unsupported values.

# **Activity D – Error handling and retry mechanisms**

## **Step 17: Observe the error-handling implementation**

In `lab.py`, we handle different model failures.

```python
except AuthenticationError:
    print("ERROR: Invalid API credentials.")

except RateLimitError:
    print("ERROR: Rate limit or quota exceeded.")

except APITimeoutError:
    print("ERROR: Model request timed out.")

except APIConnectionError:
    print("ERROR: Unable to connect to model.")
```

The objective is to return meaningful errors rather than expose an unhandled traceback to application users.

## **Step 18: Simulate an invalid model**

Temporarily modify the `.env` file:

```dotenv
LLM_MODEL=invalid-training-model
```

Execute:

```bash
python module02/lab.py summary
```

Expected output will typically be:

```text
ERROR: API returned HTTP 404
```

Depending on the provider, another appropriate request error may be returned.

Restore the correct model name in `.env`.

### **What happened internally?**

The client successfully attempted to communicate with the configured provider, but the requested model was unavailable or invalid.

An invalid model name is generally not a temporary failure. Retrying with the same name will not solve the problem.

## **Step 19: Understand the retry mechanism**

In `llm_client.py`:

```python
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0,
    max_retries=2
)
```

The SDK attempts retries for eligible transient errors.

However, rather than deliberately exceeding API rate limits or consuming unnecessary credits, we can simulate a retry operation locally.

Optional: To observe exponential backoff locally, run the following code in a Python interactive terminal (enter `python`, paste the code, then enter a blank line to execute the loop). Exit with `exit()` when finished.

```python
import time

for attempt in range(3):

    try:

        print("Attempt:", attempt + 1)

        if attempt < 2:
            raise TimeoutError(
                "Simulated temporary failure"
            )

        print("Request successful")
        break

    except TimeoutError:

        if attempt == 2:
            raise

        delay = 2 ** attempt

        print("Retry after", delay, "seconds")

        time.sleep(delay)
```

Expected output:

```text
Attempt: 1
Retry after 1 seconds

Attempt: 2
Retry after 2 seconds

Attempt: 3
Request successful
```

This code does not communicate with an external API. It demonstrates exponential backoff using simulated failures.

For the actual application, we rely on the SDK's built-in retry mechanism.

### **Step 20: Final successful execution**

Restore the correct `.env` configuration and run:

```bash
python module02/lab.py json
```

Expected:

```text
Validation: PASS
```

**Validation checkpoint:** You understand common API failures, graceful error handling and controlled retries.

## Complete lab command cheat sheet

You can use this table as a quick reference.

| Command                                                 | Purpose                        |
| ------------------------------------------------------- | ------------------------------ |
| `python module02/lab.py summary`                        | Summarise the incident         |
| `python module02/lab.py qa --question "What happened?"` | Answer a question              |
| `python module02/lab.py zero`                           | Zero-shot classification       |
| `python module02/lab.py few`                            | Few-shot classification        |
| `python module02/lab.py role`                           | Role-based analysis            |
| `python module02/lab.py creative --temperature 0.1`     | Low temperature                |
| `python module02/lab.py creative --temperature 0.9`     | High temperature               |
| `python module02/lab.py summary --max-tokens 30`        | Restricted output              |
| `python module02/lab.py json`                           | Structured JSON and validation |

## End-to-end mental model

By the end of this lab, you should understand the following application flow.

```text
Application Data
       |
       v
Python Data Structures
       |
       v
Reusable Prompt Template
       |
       v
System + User Messages
       |
       v
Model API Client
       |
       v
LLM Inference
       |
       v
Generated Response
       |
       v
JSON Parsing
       |
       v
Application Validation
       |
       v
Business Application
```

### **Responsibility of each component**

| Component          | Responsibility                               |
| ------------------ | -------------------------------------------- |
| Python             | Application logic and integration            |
| Prompt template    | Defines task and instructions                |
| LLM API client     | Communicates with the model                  |
| LLM                | Generates the requested content              |
| JSON parser        | Converts generated text into Python data     |
| Validator          | Enforces structural application requirements |
| Exception handling | Manages execution failures                   |

One important takeaway is that **the LLM is a component of the application, not the entire application itself.**

## Common troubleshooting scenarios

| Issue                      | Probable cause                                 | Resolution                                        |
| -------------------------- | ---------------------------------------------- | ------------------------------------------------- |
| `No module named openai`   | SDK not installed                              | Run `python -m pip install openai`                |
| Authentication error       | Invalid OpenAI API key                         | Verify `.env` credentials                         |
| HTTP 429                   | Rate limit or insufficient quota               | Check provider limits and credits                 |
| HTTP 404                   | Incorrect model name                           | Verify configured model                           |
| Connection refused         | Ollama not running                             | Start the Ollama application or server            |
| Model not found            | Local model not downloaded                     | Run `ollama pull qwen3:4b`                        |
| Very slow response         | Limited laptop resources                       | Use hosted model or reduce workload               |
| Empty model response       | Output limit or reasoning overhead             | Increase token budget and check thinking settings |
| Invalid JSON               | Truncation or unsupported response mode        | Check finish reason, model and endpoint support   |
| Validation failure         | Unexpected JSON attributes or values           | Improve prompt or enforce JSON Schema             |
| Incorrect factual response | Insufficient context or hallucination          | Verify against evidence                           |
| Incorrect provider used    | Existing environment variables override `.env` | Check environment and provider configuration      |

### **Important Ollama consideration**

Small local models may have weaker instruction-following capabilities compared with larger hosted models. They can also take considerably longer on CPU-only laptops.

Comparing model behaviour helps illustrate why model selection and evaluation matter.

If local responses are too slow, use an available hosted model or a compatible smaller local model, if available.

## Lab completion checklist

- [ ] Received a response from the configured LLM.
- [ ] Generated an incident summary and answered questions using incident evidence.
- [ ] Compared zero-shot, few-shot and role-based prompts.
- [ ] Observed temperature and output token limits.
- [ ] Generated structured JSON and received `Validation: PASS`.
- [ ] Confirmed that the validator rejects an unsupported priority.
- [ ] Observed a handled invalid-model error and restored the correct configuration.
- [ ] Successfully executed the final JSON analysis.
