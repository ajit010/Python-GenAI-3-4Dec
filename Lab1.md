# Lab 1 – Build a Python API Integration Client

**Duration:** 25 minutes

**Difficulty:** Beginner to intermediate

**Cost:** Free

**API key required:** No (provider configuration only; no LLM calls are made).

**Business scenario:** An enterprise IT support team wants to develop a GenAI assistant capable of retrieving support ticket information from an external application and preparing that information for LLM-based analysis.

Before integrating an LLM, you need to understand how to retrieve, process and validate external information using Python.

For this lab, we will use JSONPlaceholder, a public test API. Its sample tasks will represent simulated support tickets.

### **Lab architecture**

```text
Participant
     |
     v
Python API Client
     |
     | HTTP GET
     v
External Test API
     |
     | JSON Response
     v
Python Data Processing
     |
     v
Structured Support Ticket
     |
     v
Ready for LLM Integration (Module 2)
```

Exception handling and environment-based configuration will be implemented within the Python API client.

### **Lab activities**

| Activity  | Task                                        | Time       |
| --------- | ------------------------------------------- | ---------- |
| A         | Configure Python environment                | 5 min      |
| B         | Consume API and process JSON                | 7 min      |
| C         | Implement exception handling and debugging  | 8 min      |
| D         | Configure provider settings and credentials | 5 min      |
| **Total** |                                             | **25 min** |

## **Activity A – Configure the Python environment**

### **Step 1: Verify Python installation**

Open the VS Code terminal.

```text
python --version
```

Recommended:

```text
Python 3.11.x
```

Python 3.10 or later is the curriculum requirement.

### **Step 2: Create the training project**

```text
mkdir python-genai-engineering
cd python-genai-engineering
```

Create a virtual environment:

```text
python -m venv .venv
```

### **Step 3: Activate the virtual environment**

**Windows PowerShell:**

```text
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```text
.venv\Scripts\activate.bat
```

**Windows Git Bash:**

```text
source .venv/Scripts/activate
```

**Linux or macOS:**

```text
source .venv/bin/activate
```

After activation, you should see something similar to:

```text
(.venv) python-genai-engineering>
```

### **Step 4: Install required libraries**

```text
python -m pip install requests python-dotenv
```

These are the only additional packages required for this lab.

### **Step 5: Create the project files**

Open the project folder in VS Code and create the following structure:

```text
python-genai-engineering/
|
|-- .venv/
|-- .env
|-- .env.example
|-- .gitignore
|-- module01/
|   |-- api_client.py
|   |-- check_config.py
```

**Validation checkpoint:** Python is working, the virtual environment is activated and the required libraries are installed.

## **Activity B – Consume an external API and process JSON**

### **Step 6: Understand the external API**

Open the following URL in your browser:

[https://jsonplaceholder.typicode.com/todos/1](https://jsonplaceholder.typicode.com/todos/1)

The expected sample response is:

```json
{
    "userId": 1,
    "id": 1,
    "title": "delectus aut autem",
    "completed": false
}
```

This is synthetic test data. We will treat each task as a simulated support ticket.

| API attribute | Our business interpretation |
| ------------- | --------------------------- |
| `userId`      | Assigned user               |
| `id`          | Support ticket ID           |
| `title`       | Ticket description          |
| `completed`   | Ticket completion status    |

### **Step 7: Create the Python API client**

Open `module01/api_client.py` and add:

```python
import requests
import json


def get_ticket(ticket_id):
    url = (
        "https://jsonplaceholder.typicode.com"
        f"/todos/{ticket_id}"
    )

    response = requests.get(url, timeout=10)

    response.raise_for_status()

    return response.json()


def process_ticket(data):
    ticket = {
        "ticket_id": data["id"],
        "assigned_user": data["userId"],
        "description": data["title"],
        "status": (
            "RESOLVED"
            if data["completed"]
            else "OPEN"
        )
    }

    return ticket


if __name__ == "__main__":

    data = get_ticket(1)

    ticket = process_ticket(data)

    print(json.dumps(ticket, indent=4))
```

### **Step 8: Execute the application**

From the project root:

```text
python module01/api_client.py
```

Expected output:

```json
{
    "ticket_id": 1,
    "assigned_user": 1,
    "description": "delectus aut autem",
    "status": "OPEN"
}
```

### Understand the code

| Code                          | Responsibility                                        |
| ----------------------------- | ----------------------------------------------------- |
| `get_ticket(1)`               | Retrieves ticket information                          |
| `requests.get()`              | Sends the HTTP request                                |
| `response.raise_for_status()` | Checks for HTTP errors                                |
| `response.json()`             | Converts JSON into Python data                        |
| `process_ticket(data)`        | Transforms raw data into business information         |
| `json.dumps()`                | Converts Python data into formatted JSON              |
| `__name__ == "__main__"`      | Executes the main section when the file runs directly |

### **Why are we transforming the API response?**

The raw API response contains technical attributes such as:

```json
{
    "completed": false
}
```

We convert this into more meaningful business information:

```json
{
    "status": "OPEN"
}
```

In Module 2, we can provide structured ticket information like this to an LLM for summarisation and classification.

**Validation checkpoint:** You successfully retrieve external information, extract JSON attributes and transform them into a structured support ticket.

## **Activity C – Implement exception handling and debugging**

### **Step 9: Simulate an API failure**

In `api_client.py`, change:

```text
data = get_ticket(1)
```

To:

```text
data = get_ticket(99999)
```

Execute:

```text
python module01/api_client.py
```

Expected result:

```text
requests.exceptions.HTTPError:
404 Client Error: Not Found
```

The exact error formatting may vary.

### Observe the failure

The requested ticket does not exist. The external API returned HTTP 404, and `raise_for_status()` raised an exception that was not handled.

The application terminated with a traceback.

### **Step 10: Improve the application**

Replace `api_client.py` with the following updated version:

```python
import requests
import json
import sys


def get_ticket(ticket_id):

    url = (
        "https://jsonplaceholder.typicode.com"
        f"/todos/{ticket_id}"
    )

    response = requests.get(url, timeout=10)

    response.raise_for_status()

    return response.json()


def process_ticket(data):

    return {
        "ticket_id": data["id"],
        "assigned_user": data["userId"],
        "description": data["title"],
        "status": (
            "RESOLVED"
            if data["completed"]
            else "OPEN"
        )
    }


if __name__ == "__main__":

    try:

        ticket_id = (
            int(sys.argv[1])
            if len(sys.argv) > 1
            else 1
        )

        data = get_ticket(ticket_id)

        ticket = process_ticket(data)

        print(json.dumps(ticket, indent=4))

    except requests.exceptions.Timeout:

        print("ERROR: API request timed out.")

    except requests.exceptions.ConnectionError:

        print("ERROR: Unable to connect to API.")

    except requests.exceptions.HTTPError as error:

        print(
            f"ERROR: API returned HTTP "
            f"{error.response.status_code}"
        )

    except requests.exceptions.RequestException:

        print("ERROR: API request failed.")

    except (ValueError, KeyError):

        print("ERROR: Invalid input or API response.")
```

### **Step 11: Test successful and unsuccessful requests**

**Test 1 – Valid ticket**

```text
python module01/api_client.py 1
```

Expected: Structured support ticket with status `OPEN`.

**Test 2 – Completed ticket**

```text
python module01/api_client.py 4
```

Expected: Structured support ticket with status `RESOLVED`.

**Test 3 – Nonexistent ticket**

```text
python module01/api_client.py 99999
```

Expected:

```text
ERROR: API returned HTTP 404
```

**Test 4 – Invalid input**

```text
python module01/api_client.py abc
```

Expected:

```text
ERROR: Invalid input or API response.
```

### Observe the result

The application now handles common errors and returns understandable messages instead of terminating with an unhandled traceback.

This same engineering principle applies when communicating with an LLM API.

In Module 2, we will encounter additional model-related failures such as authentication errors, rate limits and token limits.

**Validation checkpoint:** Both successful and unsuccessful requests are handled appropriately.

## **Activity D – Configure environment variables and API credentials**

### Step 12: Configure the `.env` file

Choose either OpenAI or local Ollama for your configuration.

**Option A – OpenAI**

```text
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_actual_api_key
```

**Option B – Local Ollama**

```text
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
```

The OpenAI model name is an example. Model availability will be checked in Module 2. If you do not have an API key yet, leave the placeholder unchanged; you can still complete this lab.

For Ollama, `ollama` is a dummy API key used for SDK compatibility.

No model request is made during this module.

### Step 13: Create `.env.example`

```text
LLM_PROVIDER=
LLM_MODEL=
LLM_BASE_URL=
OPENAI_API_KEY=
```

This file is a shareable configuration template because it contains no actual secrets.

### Step 14: Configure `.gitignore`

```text
.venv/
.env
__pycache__/
*.pyc
```

This prevents these untracked files from being accidentally added to Git. It does not remove secrets that have already been committed.

### **Step 15: Create the configuration validation script**

Open `module01/check_config.py`:

```python
import os
from pathlib import Path
from dotenv import load_dotenv


root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")


provider = os.getenv("LLM_PROVIDER")
model = os.getenv("LLM_MODEL")
base_url = os.getenv("LLM_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")


print("LLM Provider:", provider)
print("Model:", model)
print("Base URL:", base_url)

if api_key and api_key != "your_actual_api_key":
    print("API credential configured: YES")
else:
    print("API credential configured: NO")
```

### **Step 16: Execute the script**

```text
python module01/check_config.py
```

Expected output for OpenAI (with a credential configured):

```text
LLM Provider: openai
Model: gpt-4o-mini
Base URL: https://api.openai.com/v1
API credential configured: YES
```

If you left the OpenAI key placeholder unchanged, the last line will show `API credential configured: NO`. This is acceptable for Lab 1.

Expected output for Ollama:

```text
LLM Provider: ollama
Model: qwen3:4b
Base URL: http://localhost:11434/v1
API credential configured: YES
```

### **What is happening internally?**

`load_dotenv()` loads the configuration from the `.env` file.

`os.getenv()` retrieves the corresponding configuration value from the process environment.

The script verifies that a credential value has been configured without displaying the secret.

It does not verify whether the key is valid or whether the model endpoint is reachable. That will happen in Module 2.

### **Why did we create this configuration now?**

In the next module, we will reuse the same configuration to connect to either OpenAI or Ollama.

You will not need to modify the application logic repeatedly to switch between providers.

**Validation checkpoint:** Provider configuration is successfully loaded without exposing the API key.

## Common troubleshooting scenarios


| Issue                         | Probable cause                       | Resolution                                |
| ----------------------------- | ------------------------------------ | ----------------------------------------- |
| Python is not recognised      | Python missing from PATH             | Verify Python installation                |
| PowerShell activation fails   | Execution policy restriction         | Use Command Prompt or Git Bash            |
| `No module named requests`    | Package missing or wrong environment | Run `python -m pip install requests`      |
| `No module named dotenv`      | Package missing                      | Run `python -m pip install python-dotenv` |
| Connection error              | Internet or proxy issue              | Verify network and API access             |
| HTTP 404                      | Invalid ticket ID                    | Test using ticket ID `1`                  |
| Configuration displays `None` | Missing `.env` or incorrect variable | Verify file and variable names            |
| API credential configured: NO | Credential missing or placeholder    | Configure the appropriate value           |

If the external test API is blocked by your organization’s network, contact your trainer for assistance.

## Lab completion checklist

- [ ] Created and activated the Python virtual environment.
- [ ] Retrieved a valid support ticket and transformed the JSON response.
- [ ] Tested resolved, nonexistent and invalid ticket inputs.
- [ ] Configured `.env`, `.env.example` and `.gitignore`.
- [ ] Executed `check_config.py` without displaying the API credential.

You are now ready for LLM integration in Module 2.
