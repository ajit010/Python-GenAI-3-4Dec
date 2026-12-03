# Ollama Local Setup and API Integration Guide

## Overview

**Ollama does not require an API key when running locally.** Participants can access its API without creating an account or purchasing credits.

Ollama runs an API server on their own laptop, unlike OpenAI, which provides a hosted API.

## Step 1 – Install Ollama

Download and install Ollama from [https://ollama.com/download](https://ollama.com/download).

## Step 2 – Download the Models

Open Command Prompt or PowerShell and run:

```powershell
ollama pull qwen3:4b
```

For embeddings, which we will require for the RAG labs, download the following model:

```powershell
ollama pull nomic-embed-text
```

## Step 3 – Test the Model

Run the following command:

```powershell
ollama run qwen3:4b
```

Enter a question:

```text
Explain Generative AI in three sentences.
```

Type `/bye` to exit.

## Step 4 – Verify the API Endpoint

Ollama automatically runs its local API server at:

```text
http://localhost:11434
```

Open the following URL in your browser:

[http://localhost:11434](http://localhost:11434)

**Expected output:**

```text
Ollama is running
```

## Step 5 – Access Ollama Using Python

Install the OpenAI Python SDK:

```powershell
pip install openai
```

Create a file named `test_ollama.py` with the following code:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

response = client.chat.completions.create(
    model="qwen3:4b",
    messages=[
        {"role": "user", "content": "What is RAG?"}
    ]
)

print(response.choices[0].message.content)
```

Run the Python script:

```powershell
python test_ollama.py
```

> **Note:** `api_key="ollama"` is simply a dummy value. The OpenAI SDK requires a value, but the local Ollama server ignores it.

## OpenAI vs. Local Ollama Configuration

| Parameter | OpenAI | Local Ollama |
| --- | --- | --- |
| API key | Actual secret key | `ollama` (dummy value) |
| Base URL | `https://api.openai.com/v1` | `http://localhost:11434/v1` |
| Model hosting | Cloud | Local laptop |
| API charges | Yes | None |
| Internet required during inference | Yes | No, once local models are downloaded |
| Account required | Yes | No |
| Python SDK | OpenAI | OpenAI-compatible |

## What About Ollama Cloud?

If you specifically want a hosted Ollama API, you can create a real API key at [Ollama API Key Settings](https://ollama.com/settings/keys). Cloud usage is subject to plan limits.
