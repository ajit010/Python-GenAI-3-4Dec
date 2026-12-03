# Lab 3 – Build an Enterprise Semantic Search Engine

**Duration:** 40 minutes

**Difficulty:** Beginner to intermediate

**Cost:** Free using Ollama, usage-based using OpenAI.

**Additional infrastructure:** None.

**Vector database:** Local ChromaDB.

**Prerequisites:** Complete Labs 1 and 2, reuse the existing Python virtual environment, and have access to OpenAI or a running local Ollama installation. The 40-minute estimate assumes dependencies and any required local model downloads are ready.

### **Business scenario**

An enterprise IT support team maintains multiple troubleshooting documents, operational procedures, historical incidents and employee policies.

Support engineers currently search these documents manually.

The organisation wants a semantic search application that can:

- Understand natural-language search queries.
- Retrieve relevant enterprise documents.
- Rank documents based on semantic similarity.
- Filter approved and draft documents.
- Restrict searches to specific departments.

In this module, we will build the retrieval component. In Module 4, we will connect this component to an LLM to generate answers.

### **Lab architecture**

```
           DOCUMENT INGESTION
           ------------------

       Enterprise Documents
                |
                v
         Embedding Model
         /             \
     OpenAI           Ollama
         \             /
                v
        Document Embeddings
                |
                v
            ChromaDB
      (Vectors + Text + Metadata)


           SEMANTIC SEARCH
           ---------------

           User Question
                |
                v
         Embedding Model
                |
                v
          Question Vector
                |
                v
            ChromaDB
                |
        Similarity Search
        + Metadata Filter
                |
                v
        Ranked Documents
```

### **Lab activities and time allocation**

| Activity  | Task                                             | Duration   |
| --------- | ------------------------------------------------ | ---------- |
| A         | Configure environment and generate embeddings    | 8 min      |
| B         | Compare semantic similarity                      | 7 min      |
| C         | Store enterprise documents in ChromaDB           | 10 min     |
| D         | Perform semantic searches and metadata filtering | 15 min     |
| **Total** |                                                  | **40 min** |

Copy the three Python code blocks into the specified files, or use the supplied starter files if available. Focus on executing the commands and observing the results.

## Activity A – Configure environment and generate embeddings

### Step 1: Verify the environment

Open the same project created in Modules 1 and 2.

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

Install ChromaDB:

```
python -m pip install "chromadb>=1.0,<2"
```

The OpenAI SDK and `python-dotenv` were installed in earlier modules.

Verify ChromaDB:

```
python -c "import chromadb; print(chromadb.__version__)"
```

### Step 2: Configure the embedding model

We will reuse the `.env` file created in Module 1.

### **Option A – OpenAI**

```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_actual_api_key

EMBEDDING_MODEL=text-embedding-3-small
```

### **Option B – Ollama**

```
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama

EMBEDDING_MODEL=nomic-embed-text
```

If using Ollama, verify that the embedding model is available.

```
ollama list
```

If not available:

```
ollama pull nomic-embed-text
```

Nomic Embed Text is a dedicated embedding model available through Ollama. Ollama also supports the OpenAI-compatible embeddings endpoint. 


### **Embedding model usage**

You do not need to run:

```
ollama run nomic-embed-text
```

This is an embedding model, not a conversational model. Our Python application will invoke it through the embedding API.

Also, we do not need to invoke `qwen3:4b` or `gpt-4o-mini` during Module 3.

There is no text generation in this lab.

### Step 3: Create the Module 3 directory

```
mkdir module03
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
|   |-- api_client.py
|   |-- check_config.py
|
|-- module02/
|   |-- llm_client.py
|   |-- prompts.py
|   |-- lab.py
|
|-- module03/
    |-- embedding_client.py
    |-- documents.py
    |-- lab.py
```

A local `chroma_db` directory will be created automatically during the lab.

### Step 4: Create a reusable embedding client

Create `module03/embedding_client.py`:

```python
import os
import math

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


root_dir = Path(__file__).resolve().parents[1]

load_dotenv(root_dir / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("OPENAI_API_KEY")

if not all([EMBEDDING_MODEL, BASE_URL, API_KEY]):
    raise ValueError("Missing embedding configuration.")


client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=60.0,
    max_retries=2
)


def generate_embeddings(texts, is_query=False):

    # Nomic uses task-specific prefixes
    # for retrieval-oriented embeddings.
    if "nomic-embed-text" in EMBEDDING_MODEL:

        prefix = (
            "search_query: "
            if is_query
            else "search_document: "
        )

        texts = [
            prefix + text
            for text in texts
        ]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    ordered_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    return [
        item.embedding
        for item in ordered_data
    ]


def cosine_similarity(a, b):

    if len(a) != len(b):
        raise ValueError("Vector dimension mismatch.")

    dot_product = sum(
        x * y for x, y in zip(a, b)
    )

    magnitude_a = math.sqrt(
        sum(x * x for x in a)
    )

    magnitude_b = math.sqrt(
        sum(y * y for y in b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    return dot_product / (
        magnitude_a * magnitude_b
    )
```

### **Important code explanation**

| Code                         | Responsibility                                    |
| ---------------------------- | ------------------------------------------------- |
| `load_dotenv()`              | Loads provider and embedding configuration        |
| `OpenAI()`                   | Creates the compatible API client                 |
| `EMBEDDING_MODEL`            | Specifies which embedding model to invoke         |
| `client.embeddings.create()` | Sends text to the embedding endpoint              |
| `input=texts`                | Supports generating embeddings for multiple texts |
| `item.embedding`             | Extracts the numerical vector                     |
| `cosine_similarity()`        | Calculates directional similarity                 |

### **Why are we using prefixes for Nomic?**

You will notice the following two prefixes:

```
search_document:
search_query:
```

Some embedding models are trained to distinguish between documents being indexed and questions being searched.

The Nomic model documentation recommends task-specific prefixes for retrieval. 


For example:

```
search_document: Application troubleshooting guide
```

versus:

```
search_query: Why is my application unavailable?
```

This is model-specific preprocessing, not a general requirement for every embedding model.

Our reusable client handles this automatically.

### Step 5: Generate your first embedding

From the project root, execute:

```
python -c "from module03.embedding_client import generate_embeddings; v=generate_embeddings(['Application is unavailable'])[0]; print('Dimensions:',len(v)); print('First five values:',v[:5])"
```

### **Illustrative output – OpenAI**

```
Dimensions: 1536

First five values:
[0.0128, -0.0271, 0.0542, -0.0186, 0.0331]
```

### **Illustrative output – Ollama Nomic**

```
Dimensions: 768

First five values:
[0.0342, -0.0129, 0.0876, -0.0431, 0.0192]
```

Actual numerical values will differ. The dimensions shown are the typical defaults for the selected models. OpenAI's `text-embedding-3-small` defaults to 1,536 dimensions. 


### **What happened internally?**

```
Python Command
      |
      v
generate_embeddings()
      |
      v
Embedding API Request
      |
      v
OpenAI / Nomic Embedding Model
      |
      v
Numerical Vector
      |
      v
Print Vector Length and First Five Values
```

### **Understanding the result**

The model did not generate an answer about why the application is unavailable. It converted the sentence into a numerical representation that can be used for similarity comparisons.

**Validation checkpoint:** You successfully generate a numerical vector using their configured embedding provider.

## Activity B – Compare semantic similarity

### Step 6: Create sample enterprise documents

Create `module03/documents.py`:

```python
DOCUMENTS = [

    {
        "id": "DOC-001",
        "title": "Application Availability Runbook",
        "department": "IT",
        "category": "application",
        "status": "approved",
        "text": (
            "When a web application returns HTTP 503 "
            "or becomes unavailable, check application "
            "readiness, replica health, backend service "
            "availability and application logs."
        )
    },

    {
        "id": "DOC-002",
        "title": "Database Connectivity Runbook",
        "department": "IT",
        "category": "database",
        "status": "approved",
        "text": (
            "When an application reports database "
            "connection timeouts, verify database "
            "availability, network connectivity, "
            "database endpoints and credentials."
        )
    },

    {
        "id": "DOC-003",
        "title": "VPN Troubleshooting Guide",
        "department": "IT",
        "category": "network",
        "status": "approved",
        "text": (
            "If employees cannot connect to the "
            "corporate VPN, verify internet access, "
            "VPN client configuration and authentication."
        )
    },

    {
        "id": "DOC-004",
        "title": "Password Reset Procedure",
        "department": "IT",
        "category": "authentication",
        "status": "approved",
        "text": (
            "Employees who forget their passwords "
            "must use the self-service password reset "
            "portal and complete identity verification."
        )
    },

    {
        "id": "DOC-005",
        "title": "Employee Annual Leave Policy",
        "department": "HR",
        "category": "leave",
        "status": "approved",
        "text": (
            "Employees are entitled to 24 days of "
            "annual leave per calendar year. Leave "
            "requests require manager approval."
        )
    },

    {
        "id": "DOC-006",
        "title": "Expense Reimbursement Policy",
        "department": "FINANCE",
        "category": "expenses",
        "status": "approved",
        "text": (
            "Employees must submit expense claims "
            "within 30 days and attach supporting "
            "receipts for reimbursement."
        )
    },

    {
        "id": "DOC-007",
        "title": "Application HTTP 503 Draft Procedure",
        "department": "IT",
        "category": "application",
        "status": "draft",
        "text": (
            "This draft procedure discusses HTTP 503 "
            "errors, application unavailability, "
            "failed readiness checks and proposed "
            "service recovery procedures. It has "
            "not yet received operational approval."
        )
    }
]
```

All documents are synthetic training data. The employee leave and expense policies do not represent actual company policies.

### **Why have we included a draft document?**

`DOC-007` is intentionally relevant to application availability problems.

However, its metadata indicates:

```
status = draft
```

This will help you understand the difference between retrieving semantically relevant documents and retrieving documents eligible under business rules.

### Step 7: Create the main lab application

Create `module03/lab.py`:

```python
import argparse
import re

from pathlib import Path

import chromadb

from openai import APIError

from embedding_client import (
    generate_embeddings,
    cosine_similarity,
    EMBEDDING_MODEL,
    PROVIDER,
    BASE_URL
)

from documents import DOCUMENTS


DB_PATH = Path(__file__).resolve().parent / "chroma_db"

safe_model_name = re.sub(
    r"[^a-z0-9_-]",
    "_",
    EMBEDDING_MODEL.lower()
)

COLLECTION_NAME = (
    f"enterprise_{PROVIDER}_{safe_model_name}_v1"
)


def get_collection():

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": EMBEDDING_MODEL,
            "provider": PROVIDER,
            "base_url": BASE_URL
        }
    )

    metadata = collection.metadata or {}

    if (
        metadata.get("embedding_model") != EMBEDDING_MODEL
        or metadata.get("provider") != PROVIDER
        or metadata.get("base_url") != BASE_URL
    ):
        raise ValueError(
            "Collection embedding configuration mismatch."
        )

    return collection


def compare_sentences():

    sentences = [
        "Application is unavailable.",
        "The service is not responding.",
        "The employee submitted a leave request."
    ]

    vectors = generate_embeddings(sentences)

    print("Embedding dimensions:", len(vectors[0]))

    print("\nComparing sentence 1 with sentence 2:")

    print(
        "Cosine similarity:",
        round(cosine_similarity(
            vectors[0],
            vectors[1]
        ), 4)
    )

    print("\nComparing sentence 1 with sentence 3:")

    print(
        "Cosine similarity:",
        round(cosine_similarity(
            vectors[0],
            vectors[2]
        ), 4)
    )


def ingest_documents():

    collection = get_collection()

    texts = [
        doc["title"] + "\n" + doc["text"]
        for doc in DOCUMENTS
    ]

    embeddings = generate_embeddings(texts)

    ids = [
        doc["id"]
        for doc in DOCUMENTS
    ]

    metadata = [
        {
            "title": doc["title"],
            "department": doc["department"],
            "category": doc["category"],
            "status": doc["status"]
        }
        for doc in DOCUMENTS
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata
    )

    print("\nIngestion completed successfully.")

    print("Embedding model:", EMBEDDING_MODEL)
    print("Embedding dimensions:", len(embeddings[0]))
    print("Collection:", COLLECTION_NAME)
    print("Documents stored:", collection.count())
    print("Database path:", DB_PATH)


def list_documents():

    collection = get_collection()

    result = collection.get(
        include=["metadatas"]
    )

    print("\n=== STORED DOCUMENTS ===")

    for doc_id, metadata in zip(
        result["ids"],
        result["metadatas"]
    ):

        print(
            doc_id,
            "|",
            metadata["title"],
            "|",
            metadata["department"],
            "|",
            metadata["status"]
        )


def search_documents(
    question,
    top_k=3,
    department=None,
    approved_only=False
):

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError(
            "Collection is empty. Run ingest first."
        )

    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    query_vector = generate_embeddings(
        [question],
        is_query=True
    )[0]

    filters = []

    if department:
        filters.append({
            "department": department.upper()
        })

    if approved_only:
        filters.append({
            "status": "approved"
        })

    parameters = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, collection.count()),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if len(filters) == 1:
        parameters["where"] = filters[0]

    elif len(filters) > 1:
        parameters["where"] = {
            "$and": filters
        }

    result = collection.query(**parameters)

    matches = []

    for doc_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):

        matches.append({
            "id": doc_id,
            "text": text,
            "metadata": metadata,
            "distance": distance
        })

    return matches


def display_results(matches):

    print("\n=== SEARCH RESULTS ===")

    if not matches:
        print("No matching documents.")
        return

    for rank, match in enumerate(matches, start=1):

        metadata = match["metadata"]

        print(f"\nRank: {rank}")
        print("Document ID:", match["id"])
        print("Title:", metadata["title"])
        print("Department:", metadata["department"])
        print("Status:", metadata["status"])
        print(
            "Cosine distance:",
            round(match["distance"], 4)
        )
        print("Content:", match["text"])


def keyword_search(question):

    query_words = set(
        re.findall(r"\w+", question.lower())
    )

    results = []

    for doc in DOCUMENTS:

        text = doc["title"] + " " + doc["text"]

        doc_words = set(
            re.findall(r"\w+", text.lower())
        )

        matched_words = query_words & doc_words

        if matched_words:

            results.append((
                len(matched_words),
                doc["title"],
                sorted(matched_words)
            ))

    results.sort(reverse=True)

    print("\n=== KEYWORD SEARCH RESULTS ===")

    if not results:
        print("No exact word matches.")
        return

    for score, title, words in results:

        print("\nTitle:", title)
        print("Matching word count:", score)
        print("Matched words:", words)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "compare",
            "ingest",
            "list",
            "search",
            "keyword"
        ]
    )

    parser.add_argument(
        "--question",
        default="Why is the application unavailable?"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--department",
        default=None
    )

    parser.add_argument(
        "--approved-only",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.mode == "compare":
            compare_sentences()

        elif args.mode == "ingest":
            ingest_documents()

        elif args.mode == "list":
            list_documents()

        elif args.mode == "search":

            matches = search_documents(
                question=args.question,
                top_k=args.top_k,
                department=args.department,
                approved_only=args.approved_only
            )

            display_results(matches)

        elif args.mode == "keyword":
            keyword_search(args.question)

    except APIError as error:

        print("Embedding API error:", error.__class__.__name__)

    except ValueError as error:

        print("ERROR:", error)
```

### **Key functions to understand**

Focus on these four important functions:

| Function              | What you should understand              |
| --------------------- | ------------------------------------------------ |
| `compare_sentences()` | Compare numerical representations                |
| `ingest_documents()`  | Generate and store document embeddings           |
| `get_collection()`    | Create a persistent vector collection            |
| `search_documents()`  | Retrieve similar documents with optional filters |

The remaining code handles command-line arguments, output formatting and supporting operations.

### Step 8: Compare semantic similarity

Execute:

```
python module03/lab.py compare
```

Illustrative output:

```
Embedding dimensions: 1536

Comparing sentence 1 with sentence 2:
Cosine similarity: 0.8234

Comparing sentence 1 with sentence 3:
Cosine similarity: 0.2147
```

Actual values depend on the selected embedding model.

### **What is happening internally?**

We are generating embeddings for three sentences.

```
Sentence 1: Application is unavailable.

Sentence 2: The service is not responding.

Sentence 3: The employee submitted a leave request.
```

Our Python application performs two comparisons.

| Comparison               | Expected relationship |
| ------------------------ | --------------------- |
| Sentence 1 vs Sentence 2 | Higher similarity     |
| Sentence 1 vs Sentence 3 | Lower similarity      |

### **Have we used ChromaDB yet?**

No.

At this stage, we are directly comparing vectors using the mathematical cosine similarity function.

A vector database becomes particularly useful when we need to store and efficiently search many vectors.

### **Optional exercise – Compare another sentence**

In `compare_sentences()` in `module03/lab.py`, temporarily replace the third sentence with:

```
"The website is returning HTTP 503 errors."
```

Execute the comparison again.

Observe whether the similarity between the first and third sentences increases. Restore the original sentence afterwards.

**Validation checkpoint:** You understand that related sentences can have similar numerical representations despite containing different words.

## Activity C – Store enterprise documents in ChromaDB

### Step 9: Ingest documents into ChromaDB

Execute:

```
python module03/lab.py ingest
```

Illustrative output for OpenAI:

```
Ingestion completed successfully.

Embedding model: text-embedding-3-small
Embedding dimensions: 1536
Collection: enterprise_openai_text-embedding-3-small_v1
Documents stored: 7
Database path: .../module03/chroma_db
```

Illustrative output for Ollama:

```
Ingestion completed successfully.

Embedding model: nomic-embed-text
Embedding dimensions: 768
Collection: enterprise_ollama_nomic-embed-text_v1
Documents stored: 7
Database path: .../module03/chroma_db
```

### **What happened when we executed the ingestion command?**

```
python module03/lab.py ingest
              |
              v
      ingest_documents()
              |
              v
    Open/Create Collection
              |
              v
       Load DOCUMENTS
              |
              v
    Extract Document Text
              |
              v
    Generate Embeddings
              |
              v
    Store IDs, Text, Vectors,
          and Metadata
              |
              v
        7 Stored Records
```

### **Step-by-step internal working**

**Step A – Extract document text**

```
texts = [
    doc["title"] + "\n" + doc["text"]
    for doc in DOCUMENTS
]
```

We create a list containing seven document texts.

**Step B – Generate embeddings**

```
embeddings = generate_embeddings(texts)
```

The embedding model returns a vector for each document.

```
Document 1 --> Vector 1
Document 2 --> Vector 2
Document 3 --> Vector 3
...
Document 7 --> Vector 7
```

**Step C – Store the records**

```
collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings,
    metadatas=metadata
)
```

Each document is stored with its identifier, content, embedding and metadata.

### Step 10: Understand the ChromaDB collection

Look at the following code:

```
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
```

### **What does PersistentClient do?**

It allows ChromaDB to store its collection data locally on disk.

If we terminate the Python application and execute it again, the stored documents remain available.

We do not need to regenerate all document embeddings for every search.

### **What is a collection?**

A collection is a logical grouping of records within ChromaDB.

Think of it as being conceptually similar to a database table, although its storage and query mechanisms are different.

```
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)
```

### **Important configuration**

| Configuration             | Meaning                                         |
| ------------------------- | ----------------------------------------------- |
| `name`                    | Collection identifier                           |
| `embedding_function=None` | Our application explicitly generates embeddings |
| `hnsw`                    | Vector index configuration                      |
| `space="cosine"`          | Use cosine distance for retrieval               |

ChromaDB supports configuring its collection distance function through HNSW settings. 


### **Why are we disabling the default embedding function?**

Because this makes it clear where embeddings are generated.

Instead of allowing ChromaDB to automatically select an embedding function, our Python code explicitly calls OpenAI or Ollama.

This also gives us consistent control over document and query embeddings.

### **Why are we creating separate collections for different models?**

OpenAI and Nomic produce embeddings in different vector spaces and may produce different dimensions.

Therefore, we include the provider and embedding model in the collection name.

This prevents accidental mixing of incompatible embeddings when you switch providers.

### Step 11: Inspect the stored documents

Execute:

```
python module03/lab.py list
```

Expected records (order may vary):

```
=== STORED DOCUMENTS ===

DOC-001 | Application Availability Runbook
        | IT | approved

DOC-002 | Database Connectivity Runbook
        | IT | approved

DOC-003 | VPN Troubleshooting Guide
        | IT | approved

DOC-004 | Password Reset Procedure
        | IT | approved

DOC-005 | Employee Annual Leave Policy
        | HR | approved

DOC-006 | Expense Reimbursement Policy
        | FINANCE | approved

DOC-007 | Application HTTP 503 Draft Procedure
        | IT | draft
```

### **What is happening here?**

```
collection.get(
    include=["metadatas"]
)
```

This retrieves stored records without performing semantic similarity search.

### Difference between `get()` and `query()`

| `collection.get()`             | `collection.query()`          |
| ------------------------------ | ----------------------------- |
| Retrieves stored records       | Performs similarity search    |
| Can retrieve by ID             | Uses a query vector           |
| No similarity ranking required | Returns ranked matches        |
| Useful for inspection          | Useful for semantic retrieval |

ChromaDB provides both operations for these different retrieval requirements. 


### **Optional exercise – Repeat ingestion**

Execute the ingestion command again.

```
python module03/lab.py ingest
```

The document count should remain seven.

Why?

We used:

```
collection.upsert()
```

Upsert inserts new records or updates existing records with the same identifiers.

This avoids adding duplicate records with different identifiers during repeated execution. It does, however, regenerate the embeddings in our current classroom implementation.

**Validation checkpoint:** Seven documents are stored in a persistent local ChromaDB collection.

## Activity D – Semantic search and metadata filtering

### Step 12: Perform the first semantic search

Execute:

```
python module03/lab.py search --question "My application is not responding"
```

Illustrative output:

```
=== SEARCH RESULTS ===

Rank: 1
Document ID: DOC-001
Title: Application Availability Runbook
Department: IT
Status: approved
Cosine distance: 0.1834

Rank: 2
Document ID: DOC-007
Title: Application HTTP 503 Draft Procedure
Department: IT
Status: draft
Cosine distance: 0.2912

Rank: 3
Document ID: DOC-002
Title: Database Connectivity Runbook
Department: IT
Status: approved
Cosine distance: 0.4831
```

The actual output also includes document content. Rankings and distances are illustrative.

### **What happened internally?**

```
User Question:
"My application is not responding"
              |
              v
generate_embeddings(
    [question],
    is_query=True
)
              |
              v
       Question Vector
              |
              v
      collection.query()
              |
              v
    Compare Query Vector
    with Indexed Vectors
              |
              v
      Retrieve Top-K
      Similar Documents
              |
              v
     Display Text, Metadata
        and Distance
```

### **Important code**

```
query_vector = generate_embeddings(
    [question],
    is_query=True
)[0]
```

This converts the user's question into a vector.

Next:

```
collection.query(
    query_embeddings=[query_vector],
    n_results=3
)
```

ChromaDB uses the query vector to find nearby document vectors.

It then returns the associated document content and metadata.

### **Is ChromaDB understanding English?**

Not directly in our implementation.

The embedding model has already converted text into numerical representations.

ChromaDB primarily performs vector similarity calculations and retrieves the associated records.

### Step 13: Compare keyword search and semantic search

Use the following search phrase:

```
vacation allowance
```

### **First perform keyword search**

```
python module03/lab.py keyword --question "vacation allowance"
```

Expected output for our dataset:

```
=== KEYWORD SEARCH RESULTS ===

No exact word matches.
```

The documents use the words `annual leave` instead of `vacation allowance`.

### **Now perform semantic search**

```
python module03/lab.py search --question "vacation allowance" --top-k 1
```

Desired result:

```
Rank: 1
Document ID: DOC-005
Title: Employee Annual Leave Policy
Department: HR
Status: approved
```

### **What did we demonstrate?**

| Keyword search                             | Semantic search                           |
| ------------------------------------------ | ----------------------------------------- |
| Looks for the words vacation and allowance | Compares learned semantic representations |
| No matching words in our dataset           | Can identify the annual leave policy      |
| Returns no exact word matches              | Retrieves a potentially relevant document |

Our keyword search implementation is intentionally simple. Production keyword search engines can also support stemming, synonyms, ranking algorithms and other improvements.

The objective is to demonstrate why semantic search is useful.

### Step 14: Experiment with Top-K retrieval

Run:

```
python module03/lab.py search --question "Database connection timeout" --top-k 1
```

Desired result:

```
DOC-002
Database Connectivity Runbook
```

Now run:

```
python module03/lab.py search --question "Database connection timeout" --top-k 3
```

Observe up to three ranked documents.

### **Does Top-K guarantee relevance?**

No.

A nearest-neighbour search returns the closest available vectors, even when some of those vectors are not particularly relevant.

This is an important consideration in RAG applications.

Too many irrelevant documents can introduce noise into the LLM's context.

In Module 4, we will discuss how to handle weak retrieval results and insufficient information.

### Step 15: Implement metadata-based filtering

### **Test A – Search without filtering**

```
python module03/lab.py search --question "HTTP 503 application unavailable" --top-k 7
```

Inspect the results.

You should see both approved and draft documents, including:

```
DOC-001 | approved

DOC-007 | draft
```

### **Business problem**

The draft document may be semantically relevant, but the organisation does not want unapproved operational procedures included in its knowledge assistant.

Semantic similarity alone cannot enforce that requirement.

### **Test B – Retrieve only approved documents**

```
python module03/lab.py search --question "HTTP 503 application unavailable" --top-k 3 --approved-only
```

Expected behaviour:

```
Only documents marked approved are returned.

DOC-007 must not appear.
```

### **What changed internally?**

Our Python application added the following filter:

```
where={
    "status": "approved"
}
```

ChromaDB restricts the query results to eligible records.

### **Mental model**

```
All Documents
      |
      v
Eligible Records:
Status = approved
      |
      v
Semantic Ranking
      |
      v
Approved Search Results
```

This is a conceptual representation of filtered retrieval, not a claim about the database's exact internal execution order.

### Step 16: Combine multiple metadata filters

Execute:

```
python module03/lab.py search --question "Users cannot access the application" --department IT --approved-only
```

Expected behaviour:

- All returned documents belong to the IT department.
- All returned documents have approved status.
- HR and Finance documents are excluded.
- Draft documents are excluded.

### **What is happening internally?**

```
where={
    "$and": [
        {"department": "IT"},
        {"status": "approved"}
    ]
}
```

ChromaDB supports metadata filtering in its similarity query interface. 


### **Real-world enterprise interpretation**

Suppose an enterprise has one knowledge base containing documents from multiple departments.

The application may restrict retrieval to the appropriate department or document classification before allowing an LLM to process the retrieved content.

In production, these restrictions must come from authenticated user permissions or trusted application policy, not arbitrary user-supplied command-line options.

### Step 17: Demonstrate an unsupported question

Execute:

```
python module03/lab.py search --question "How do I repair a washing machine?" --top-k 1
```

You may still receive one document.

### **Understanding weak retrieval results**

Why did the vector database return a document when our knowledge base contains nothing about washing machines?

Because similarity search attempts to find the closest available vector.

The nearest document is not necessarily a sufficiently relevant document.

```
Closest available document
          does not equal
Relevant supporting evidence
```

### **How can we address this?**

In production applications, we can use relevance thresholds calibrated against representative queries, reranking, retrieval evaluation and insufficient-information handling.

We will introduce these concepts in the RAG module.

**Validation checkpoint:** You can perform semantic retrieval, control the number of results and enforce metadata filters.

## Complete lab command cheat sheet

| Command                                                                               | Purpose                                |
| ------------------------------------------------------------------------------------- | -------------------------------------- |
| `python module03/lab.py compare`                                                      | Compare semantic similarity            |
| `python module03/lab.py ingest`                                                       | Generate and store document embeddings |
| `python module03/lab.py list`                                                         | Inspect stored documents               |
| `python module03/lab.py keyword --question "vacation allowance"`                      | Perform keyword matching               |
| `python module03/lab.py search --question "vacation allowance"`                       | Perform semantic search                |
| `python module03/lab.py search --question "Database timeout" --top-k 1`               | Retrieve one result                    |
| `python module03/lab.py search --question "HTTP 503" --approved-only`                 | Retrieve approved documents            |
| `python module03/lab.py search --question "HTTP 503" --department IT --approved-only` | Apply multiple filters                 |

For the 40-minute lab, prioritize embedding generation, comparison, ingestion, keyword versus semantic search and metadata filtering. Complete the additional Top-K variations and unsupported-question tests if time permits.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| `No module named chromadb` | Activate the existing virtual environment and repeat the ChromaDB installation command. |
| Missing embedding configuration | Check `EMBEDDING_MODEL`, `LLM_BASE_URL` and `OPENAI_API_KEY` in `.env`. |
| Embedding API error | Verify the configured provider, API credentials, model availability and endpoint connectivity. |
| Ollama model unavailable | Start Ollama, run `ollama list`, and download `nomic-embed-text` if necessary. |
| Collection is empty | Run `python module03/lab.py ingest` with your current provider configuration. |
| Collection configuration mismatch | Check that the provider, embedding model and endpoint match the configuration used to create the collection. |
| Unexpected search ranking | Compare the returned text and distances; rankings can differ between embedding models. |

## Lab completion checklist

- [ ] Generated an embedding and inspected its dimensions.
- [ ] Compared the similarity of related and unrelated sentences.
- [ ] Ingested all seven synthetic documents into ChromaDB.
- [ ] Inspected stored document IDs and metadata.
- [ ] Compared keyword search with semantic search.
- [ ] Experimented with Top-K retrieval.
- [ ] Excluded draft documents using `--approved-only`.
- [ ] Combined department and approval-status filters.
- [ ] Understood why the closest document is not necessarily relevant evidence.

You now have a persistent semantic retrieval component that can be integrated with an LLM in Module 4.
