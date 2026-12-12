# Project Dependencies

This document lists all dependencies for the **Semantic Search Engine (SSE)** — a Django-based platform combining semantic vector search, generative AI (RAG pipelines), and content supervision for context-aware information retrieval.

---

## Python Package Dependencies

### Core Framework

| Package | Purpose |
|---------|---------|
| `django` | Web framework |
| `djangorestframework` | REST API layer |
| `django-rest-swagger` | API documentation |
| `django-filter` | Query filtering |

### Authentication

| Package | Purpose |
|---------|---------|
| `pyjwt` | JWT token handling |

Local module `src/sse_api/authorization/` provides Keycloak and OAuth v1/v2 authentication support.

### Machine Learning / NLP

The **engine** (`requirements.txt`) carries no model stack: embedding, reranking, tokenization, truncation,
denoising, extractive QA and token chunking are HTTP calls to the model service.  The packages of the
stack live in `requirements-models.txt` and are installed **only on the model host** (or on a
single-host deployment which wants the in-process fallbacks).

| Package | Installed by | Purpose |
|---------|--------------|---------|
| `fasttext-langdetect` | `requirements.txt` | Language detection of the query |
| `Levenshtein` | `requirements.txt` | Edit distance (denoiser score, ground-truth matching in the evaluation) |
| `openai` | `requirements.txt` | OpenAI API client (cloud LLMs) |
| `huggingface_hub` | `requirements.txt` | Hugging Face model downloads |
| `fastapi` + `uvicorn` | `requirements-models.txt` | HTTP layer of `src/sse_models` |
| `transformers` | `requirements-models.txt` | Hugging Face model pipelines (tokenizers, T5, cross-encoders, QA) |
| `torch` | `requirements-models.txt` | PyTorch deep learning framework |
| `sentence_transformers` | `requirements-models.txt` | Sentence embeddings and cross-encoding (**≥ 5.x** for the `Qwen3-Reranker` scoring head) |
| `sentencepiece` | `requirements-models.txt` (transitive) | Tokenizer for Google models |
| `spacy` | extras of `radlab-data` (`ml`, `spacy`, `lang`) | NLP processing, only when a deployment asks for it |

### Database

| Package | Purpose |
|---------|---------|
| `pymilvus` | Milvus vector database client |
| `psycopg2-binary` | PostgreSQL adapter |

### Document Processing

| Package | Purpose |
|---------|---------|
| `radlab-data` (≥ 0.0.4) | Document reader of the uploads — light core: loaders, `Document`, `DirectoryFileReader`, `TextUtils` import without `torch` / `transformers` |
| `markdown` | Markdown parsing |
| `python-docx` | Word document handling |
| `pypdf` | PDF parsing |
| `xlsxwriter` | Excel export |

### Utilities

| Package | Purpose |
|---------|---------|
| `gunicorn` | WSGI production server |
| `deepl` | DeepL translation API client |
| `Levenshtein` | String edit distance |
| `pybind11` | C++ binding (build dependency) |

### Client Library (`sse_lib/`)

| Package | Purpose |
|---------|---------|
| `requests` | HTTP transport of the standalone `sse_lib` client (and of `src/sse_api/authorization`) |

`sse_lib/` is a separate, pip-installable distribution (`pip install ./sse_lib`) that wraps the REST API of this
repository. It is not part of the server image and pulls in no other dependency — no Django, no `torch`, no `pymilvus`.
See [`sse_lib/README.md`](sse_lib/README.md).

### Dynamically Installed Packages

Installed at deployment via `src/sse_api/initialize.sh`:

| Package | Source | Purpose |
|---------|--------|---------|
| `radlab-data` | **PyPI** (`radlab-data>=0.0.4`, a regular entry of `requirements.txt`) | Document reader and text utilities of the uploads; the model stack sits in its extras (`ml`, `spacy`, `lang`, `tables`, `all`) |
| `llm-router` | Local checkout (installed by `initialize.sh`; the published `radlab-llm-router` is no longer in `requirements.txt`) | LLM routing client for local model API; the build must provide `rewrite_query`, `generative_answer_with_citations` and `enumerated_documents` |

---

## Infrastructure Dependencies (Required)

### PostgreSQL — Relational Database

- **Host:** `192.168.100.67`
- **Port:** `5457`
- **Database:** `sse_backend`
- **Config:** `configs/django-config.json` (`database` section)

Used for relational data storage and **Full-Text Search (FTS)**. The system utilizes `django.contrib.postgres` to perform weighted searches (`SearchVector`, `SearchRank`) over document text, which are then merged with vector results via RRF.

### Milvus — Vector Database

- **Host:** `192.168.100.67`
- **Port:** `19530`
- **Database:** `sse_backend`
- **Config:** `configs/milvus_config.json`

Used for semantic vector search over indexed document collections. Supports IVF_FLAT and HNSW indexing.

### LLM Router API — Generative Model Endpoint

- **Host:** `192.168.100.65:8080`
- **Config:** `configs/generative-models.json`

Provides 7 generative models via HTTP POST:

| Model | Type |
|-------|------|
| `gpt-oss:120b` | Large language model |
| `google/gemma-3-12b-it` | Instruction-tuned LLM |
| `google/gemini-2.5-flash-lite` | Fast inference model |
| `qwen3-coder:30b` | Code-focused LLM |
| `speakleash/Bielik-11B-v2.3-Instruct` | Polish instruction-tuned LLM |
| `dolphin-mistral` | Mistral-based model |
| `dolphin3:8b` | Lightweight Dolphin model |

---

## Infrastructure Dependencies (Optional)

### Keycloak — Authentication / SSO

- **Host:** `https://login.radlab.dev`
- **Config:** `configs/auth-config.json`
- **Enable via:** `ENV_USE_KC_AUTH=1`
- **Grant type:** `authorization_code`

When enabled, replaces default token-based authentication with Keycloak SSO.

### AWS S3 — Object Storage

- **Region:** `eu-central-1`
- **Config file:** `configs/aws_config.json` (must be created at deployment)
- **Enable via:** `ENV_USE_AWS=true`
- **Library:** `boto3`

Provides document object storage. Disabled by default.

### DeepL API — Translation Service

- **Endpoint:** Cloud DeepL service
- **Config:** Environment variable `DEEPL_AUTH_KEY`
- **Library:** `deepl`

Translates generated answers to Polish. Enabled when `DEEPL_AUTH_KEY` is set and the query parameter `translate_answer=true`.

### Celery / RabbitMQ — Task Queue

- **Config:** `configs/django-config.json` (`broker_url`)
- **Enable via:** `ENV_USE_CELERY=1`

Handles async background tasks (document ingestion, indexing). Disabled by default.

---

## ML Models (Local Files)

Models are loaded from `/mnt/data2/llms/models/radlab-open/` and defined in config files.  They are
loaded **by the model service** (`src/sse_models`, `requirements-models.txt`) when
`SSE_MODEL_SERVICE_ENABLED=1`; the engine process loads them only for the in-process fallback.  The
`device` of an entry is a per-model torch device string (`cpu`, `cuda:0`, `cuda:1`, …).

### Embedders (`configs/embedders.json`)

| Model | Dimensions | Target |
|-------|-----------|--------|
| `radlab/article-bi-encoder-20240901` | 1024 | cuda:0 |
| `radlab/polish-bi-encoder-mean` | 1024 | cuda:0 |
| `ipipan/silver-retriever-base-v1.1` | 768 | cuda:0 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | CPU |
| `google/embeddinggemma-300m` | 768 | cuda:0 |

### Rerankers (`configs/rerankers.json`)

| Model | Dimensions | Target |
|-------|-----------|--------|
| `radlab/polish-cross-encoder` | 1024 | cuda:0 |

### Denoiser and extractive QA (`configs/models.json`)

| Model | Target | Role of the service |
|-------|--------|---------------------|
| `radlab/polish-denoiser-t5-base` | cuda:0 | `denoise` (`POST /v1/denoise`) |
| the `extractive_qa` entry (`model_name`, `model_path`, `device`) | cuda:0 | `extractive_qa` (`POST /v1/extractive_qa`) |

---

## Docker Infrastructure

Used for local development of PostgreSQL and Milvus services:

- **PostgreSQL:** `scripts/admin/postgres.sh` — `docker run` with credentials from config
- **Milvus:** `milvusdb/milvus:v3.0.6` (`MILVUS_IMAGE` in `run.sh`) — standalone container, ports 19530/19121
  (`docker-compose.yml` still pins `v3.0.3`; the two are not the same image)

---

## Additional Directories

| Directory | Purpose |
|-----------|---------|
| `mcp/` | Corpus-read-only Model Context Protocol server of the SSE REST API (`sse-mcp`, pip-installable, own venv; search/RAG persist history; dedicated tests and CI) |
| `src/sse_tools/` | Standalone admin utilities, evaluation scripts (BLEU, ROUGE, IR metrics, hyperparameter tuner), and document converters |
| `src/sse_models/` | Standalone model service (embed, rerank, tokenize, truncate, denoise, extractive QA, token chunking — FastAPI, own `requirements-models.txt`) |
| `sse_lib/` | Standalone Python client library of the SSE REST API (installable with pip) |
| `scripts/` | Shell utility scripts for infrastructure management |

The standalone MCP package intentionally stays outside the Django/ML dependency
set. `mcp/pyproject.toml` requires `mcp>=2.3,<3.0` (Python 3.10+) and the sibling
`sse-lib>=0.1.5,<0.2.0`, plus the directly imported SDK support packages
`pydantic>=2.12,<3.0` and `httpx2>=2.10.0,<3.0` (used by the authenticated
Streamable HTTP probe); `sse_lib` itself depends
only on `requests>=2.31,<3.0`.
`sse-lib` 0.1.5 must be published before `sse-mcp` when releasing to PyPI —
0.1.3 does not contain the multi-collection constants and models imported by
the MCP server. Both standalone wheels ship `py.typed` and the Apache-2.0
license. `.github/workflows/mcp.yml` tests them on Python 3.10–3.13 and verifies
their built wheels in an isolated environment.
