# RAG Demo v1

A local RAG (Retrieval-Augmented Generation) pipeline using HuggingFace embeddings + Ollama LLM. No LangChain or external API keys required.

---

## Why this exists

RAG lets you ask questions about your own documents without fine-tuning a model. The pipeline:
1. Breaks documents into small pieces (chunks)
2. Converts each chunk into a numerical vector (embedding)
3. When you ask a question, finds the most relevant chunks by vector similarity
4. Feeds those chunks to an LLM as context so it can answer accurately

---

## Step-by-step explanation

### 1. Reading and chunking (`read_and_chunk`)

```python
def read_and_chunk(directory_path, tokenizer, chunk_size=200):
```

**What it does:** Reads every `.txt` file in a directory, splits text into words, and groups them into chunks of at most `chunk_size` tokens.

**Why it matters:** LLMs and embedding models have a maximum context window. If you send a whole book as one chunk, it won't fit. By chunking, each piece stays within the limit while preserving as much meaning as possible.

**Why word-by-word instead of sentence splitting:** Sentence splitters can create very uneven chunks. Building chunk-by-chunk with a tokenizer ensures every chunk is exactly the right size — no wasted space, no overflows.

**Edge case handled:** If a single word (e.g. a long base64 string or code snippet) exceeds `chunk_size`, it's still added as-is with a warning rather than silently dropped. This prevents data loss.

### 2. Computing embeddings (`map_document_embeddings`)

```python
def map_document_embeddings(documents, tokenizer, model):
```

**What it does:** Passes each chunk through a HuggingFace transformer model and takes the mean of the last hidden layer to produce a 768-dimensional vector.

**Why mean pooling vs. using `[CLS]` token:** Mean pooling averages all token representations, which generally gives better semantic encoding for sentence-level meaning than relying on a single classification token.

**Why `squeeze(0)` instead of `squeeze()`:** `squeeze()` removes *all* dimensions of size 1. If the hidden size ever happens to be 1 (rare but possible), it would collapse the wrong dimension. `squeeze(0)` only removes the batch dimension, which is always safe.

### 3. Computing query embeddings (`compute_embeddings`)

```python
def compute_embeddings(query, tokenizer, model):
```

Same logic as step 2, but for the user's question. The query is encoded into the same vector space as the document chunks, so we can compare them directly.

### 4. Cosine similarity scoring (`calculate_cosine_similarity_score`)

```python
def calculate_cosine_similarity_score(query_embeddings, chunk_embeddings):
```

**What it does:** Measures the angle between two vectors. A score of 1 means identical direction (very similar), 0 means orthogonal (unrelated), -1 means opposite.

**Why cosine similarity vs. Euclidean distance:** Cosine similarity is magnitude-independent — it only cares about *direction*. Two documents on the same topic but at different lengths will have similar direction but very different magnitude. Cosine similarity captures topical relevance better.

### 5. Retrieving top results (`retrieve_top_k_scores`)

```python
def retrieve_top_k_scores(query_embeddings, mapped_document_db, top_k):
```

Scores every chunk against the query and returns the `top_k` highest scores. This is a flat (exhaustive) search — fine for small datasets. For millions of documents, you'd replace this with Approximate Nearest Neighbors (ANN) like FAISS.

### 6. Generating an answer with Ollama (`generate_with_ollama`)

```python
def generate_with_ollama(prompt, model="tinyllama", url="http://localhost:11434"):
```

**What it does:** Takes the retrieved chunks and the user's question, builds a prompt with explicit context, and sends it to a locally-running Ollama model.

**Why Ollama instead of HuggingFace generative models:** Ollama keeps the LLM running as a persistent server — no need to load a separate generative model into Python memory alongside the embedding model. This saves ~2-8 GB of RAM.

**Why `urllib` instead of the `ollama` Python package:** Zero dependencies. `urllib` is part of Python's standard library, so no `pip install ollama` needed.

### 7. The main loop (`main`)

The embedding model is loaded **once** at startup, then reused for every query in the loop. This avoids the expensive model-loading step on each question. The loop continues until you type `exit`, `quit`, or `stop`.

---

## Requirements

- Python >= 3.10
- [Ollama](https://ollama.ai) running locally with a model pulled (default: `tinyllama`)

## Setup

```bash
cd rag_v1
python -m venv .venv && source .venv/bin/activate
pip install torch numpy transformers
```

## Usage

```bash
python main.py
```

The script chunks documents from `../sample_data/`, computes embeddings, and starts an interactive query loop. Type `exit`, `quit`, or `stop` to end.

## Configuration

Edit the variables at the top of `main()`:

| Variable | Default | Description |
|---|---|---|
| `directory_path` | `../sample_data` | Path to text files |
| `model_name` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model |
| `chunk_size` | `200` | Max tokens per chunk |
| `top_k` | `2` | Number of chunks to retrieve |
| `ollama_model` | `tinyllama` | Ollama model for generation |
| `ollama_url` | `http://localhost:11434` | Ollama server URL |

## Project structure

```
.
├── main.py            # RAG pipeline
├── pyproject.toml      # Dependencies
├── .gitignore
├── doc_store.json      # Generated — chunked documents
└── vector_store.json   # Generated — chunk embeddings
```
