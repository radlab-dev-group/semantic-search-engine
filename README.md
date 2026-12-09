# Semantic Search Engine

*A lightweight, extensible toolkit for preparing, indexing, and querying textual data for semantic search and downstream
NLP tasks.*

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Diagram](#architecture-diagram)
3. [Directory Layout](#directory-layout)
4. [Prerequisites](#prerequisites)
5. [Installation](#installation)
6. [Configuration](#configuration)
    - [Django Settings](#django-settings)
    - [AWS S3 Integration](#aws-s3-integration)
    - [Model Registry](#model-registry)
    - [Environment Variables](#environment-variables-summary)
7. [Data Ingestion & Preparation](#data-ingestion--preparation)
    - [Any‑Text‑to‑JSON Converter](#anytexttojson-converter)
    - [Doccano Export Converter](#doccano-export-converter)
    - [Upload & Index Pipeline](#upload--index-pipeline)
    - [Indexing Queue & Progress](#indexing-queue--progress)
8. [Semantic Indexing (Milvus)](#semantic-indexing-milvus)
    - [Embedding & Reranking Models](#embedding--reranking-models)
    - [Indexing Scripts](#indexing-scripts)
9. [Search API](#search-api)
    - [REST Endpoints](#rest-endpoints)
    - [Search Options & Filters](#search-options--filters)
    - [Searching several collections](#searching-several-collections)
    - [Query Templates & Grammar](#query-templates--grammar)
10. [Conversational RAG (Chat) Service](#conversational-rag-chat-service)
    - [Chat Lifecycle](#chat-lifecycle)
    - [RAG memory and citations](#rag-memory-and-citations)
    - [Content Supervisor](#content-supervisor)
    - [Generative Model Integration](#generative-model-integration)
11. [Python Client (`sse_lib`)](#python-client-sse_lib)
12. [Management & Administrative Tools](#management--administrative-tools)
    - [Django Management Commands](#django-management-commands)
    - [Shell Scripts](#shell-scripts)
13. [Testing & Evaluation](#testing--evaluation)
    - [The metrics of the ranking](#the-metrics-of-the-ranking-ir_metricspy)
    - [Tuning the hyperparameters](#tuning-the-hyperparameters-tune_search_parameterspy)
14. [Extending the Engine](#extending-the-engine)
15. [Contribution Guidelines](#contribution-guidelines)
16. [License](#license)

---  

## Project Overview

The **Semantic Search Engine** provides a full‑stack solution for building semantic search applications:

| Layer                                    | Purpose                                                                                                                                | Main Modules                                                             |
|------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|
| **Data Ingestion**                       | Convert raw text or annotation exports into a uniform JSON/JSONL format, optionally chunk, clean, and detect language.                 | `any_text_to_json.py`, `doccano_converter.py`                            |
| **Storage**                              | Persist raw documents and metadata in PostgreSQL (relational) and Milvus (vector) databases.                                           | `data.models`, `engine.models`, `semantic_search_engine/aws_handler.py`  |
| **Embedding & Reranking**                | Compute dense vector representations and optionally re‑rank using cross‑encoders.                                                      | `embedders_rerankers.py`, `engine.controllers.embedders_rerankers`       |
| **Search**                               | Retrieve results using **Hybrid Search** (Milvus vector + PostgreSQL text) with optional RRF merging, metadata filters, and templates. | `engine.controllers.search`, `engine.controllers.database.relational_db` |
| **RAG (Retrieval‑Augmented Generation)** | Combine retrieved snippets with LLMs (local or cloud-hosted) to generate context‑aware answers.                                        | `chat.controllers`, `engine.controllers.models`                          |
| **API Layer**                            | Expose all functionality via a clean, versioned REST API built on Django Rest Framework.                                               | `chat.api`, `data.api`, `engine.api`, `system.api`                       |
| **Administration**                       | User, organisation, and group management, plus collection lifecycle utilities.                                                         | `system.controllers`, `system.models`                                    |

The repository is deliberately modular: you can use the data preparation scripts standalone, or run the full
Django‑powered service for end‑to‑end pipelines.

---  

## Architecture Diagram

```
+----------------------+      +---------------------+      +-------------------+
|  Raw Text / Doccano  | ---> |  Ingestion Scripts  | ---> |  PostgreSQL (RDB) |
+----------------------+      +---------------------+      +-------------------+
                                   |                               |
                                   v                               v
                           +-------------------+          +-------------------+
                           |  Chunking /       |          |  Metadata &      |
                           |  Language Detect  |          |  Relations        |
                           +-------------------+          +-------------------+
                                   |                               |
                                   v                               v
                           +-------------------+          +-------------------+
                           |  JSON/JSONL Files |          |  Document Models  |
                           +-------------------+          +-------------------+
                                   |                               |
                                   +---------------+---------------+
                                                   |
                                                   v
                                         +-------------------+          +-------------------+
                                         |   Milvus (Vector) | <------> |  PostgreSQL (FTS) |
                                         +-------------------+          +-------------------+
                                                   |                              |
                                                   +--------------+---------------+
                                                                  |
                                                                  v
                                                        +-------------------+
                                                        |   Hybrid Search   |
                                                        |   (RRF Merge)     |
                                                        +-------------------+
                                                                  |
                                                                  v
                                                        +-------------------+
                                                        |   RAG (LLM)       |
                                                        +-------------------+
                                                                  |
                                                                  v
                                                        +-------------------+
                                                        |   REST API (Django)|
                                                        +-------------------+
```

---  

## Directory Layout

```
semantic-search-engine/
├── src/
│   ├── sse_api/                  # Django project (the REST API server)
│   │   ├── config/               # settings, urls, wsgi, asgi, celery
│   │   ├── core/                 # shared utilities (errors, validation, AWS, constants)
│   │   ├── chat/                 # Conversational (RAG) service
│   │   ├── data/                 # Document, collection, query‑template models
│   │   ├── engine/               # Search & generative model orchestration
│   │   ├── system/               # Organisation & user model
│   │   ├── authorization/        # Keycloak / OAuth integration
│   │   └── content_supervisor/   # Web content sanitisation
│   ├── sse_models/               # Standalone model service (embed, rerank, tokenize, …)
│   └── sse_tools/                # Standalone CLI tools
│       ├── admin/                # Users, organisations, collections
│       ├── evaluation/           # Dataset generators & search evaluators
│       ├── indexing/             # Bulk indexing helpers
│       └── installed/            # File & dataset converters
├── configs/                      # Runtime configuration (*.example.* templates tracked)
├── sse_lib/                      # Standalone, pip‑installable REST API client
│   ├── pyproject.toml
│   ├── README.md
│   └── src/sse_lib/              # client, transport, options, models, endpoints
├── scripts/                      # Thin entry points (bash) into sse_tools (admin/ + not_tested/)
├── nginx/                        # Reverse‑proxy configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt              # Server runtime dependencies (no model stack)
├── requirements-models.txt       # Model service dependencies (torch + transformers)
├── requirements-dev.txt          # Tests, linters, type checkers
├── pyproject.toml                # Build + tool configuration (black, mypy, bandit, pylint)
├── setup.cfg                     # flake8 options
├── run.sh                        # One‑command local startup (`./run.sh models` runs the model service)
├── run-models.sh                 # Launcher of the model service on its own
├── check-dev.sh                  # Local quality gate
└── README.md                     # <-- you are reading this file!
```

---  

## Prerequisites

| Component                    | Minimum Version       | Why it matters                                                                                   |
|------------------------------|-----------------------|--------------------------------------------------------------------------------------------------|
| **Python**                   | 3.11 (rc1 acceptable) | All scripts and Django run on 3.11+.                                                             |
| **pip**                      | latest                | To install dependencies from `requirements.txt`.                                                 |
| **PostgreSQL**               | 12+                   | Relational store for documents, users, collections.                                              |
| **Milvus**                   | 3.0                   | Vector database for semantic embeddings (`./run.sh` runs `milvusdb/milvus:v3.0.6`).             |
| **Django**                   | 4.x                   | Core web framework for the API layer.                                                            |
| **boto3**                    | any                   | Required only if you enable AWS S3 storage.                                                      |
| **radlab_data** package      | ≥ 0.0.4 (PyPI)        | Reads and splits the uploaded files during indexing (light core: no `torch` / `transformers` at import time — see below).  |
| **CUDA (optional)**          | 11+                   | If you want to run embeddings / LLMs on GPU.                                                     |
| **Deepl API key** (optional) | –                     | Enables answer translation.                                                                      |

All third‑party Python dependencies are listed in `requirements.txt`.

The API and the core engine are **inference-free**: they install
`requirements.txt` only, which carries no `torch`, `transformers` or
`sentence-transformers`.  Embedding, reranking, token counting, text
truncation, denoising and extractive QA are served over HTTP by the model
service (`requirements-models.txt`, installed on the model host), and the
engine refuses no request when that service is down — it degrades to its
in-process fallback when one is configured and to a plain answer otherwise.

File indexing reads the uploaded documents with the light core of the
`radlab_data` package (≥ 0.0.4, from PyPI): its document loaders, `Document`,
`DirectoryFileReader` and `TextUtils` import without `torch` or
`transformers`.  Token chunking is one of the service's operations too
(`POST /v1/chunk`): the pages of an upload are cut with the tokenizer of the
embedder of the collection, on the model host, so **no** host of the engine
installs the model stack — not the one which only answers queries, and not
the one which ingests files.  Without a configured service the reader chunks
with its own tokenizer instead, which is the only case in which an indexing
host still installs the model stack.
`src/sse_api/engine/tests/test_import_boundaries.py` guards the boundary: it
imports the engine in a process where `torch`, `transformers` and
`sentence-transformers` raise `ImportError`.

---  

## Installation

### 1. Clone the repository

```shell script
git clone https://github.com/radlab-dev-group/semantic-search-engine.git
cd semantic-search-engine
```

### 2. Create a virtual environment (highly recommended)

```shell script
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```shell script
pip install -r requirements.txt
```

> **Tip:** If you encounter a `pip` version conflict with system packages, set `export PIP_BREAK_SYSTEM_PACKAGES=1`
> before installing (as done in `full-install.sh`).

### 4. Set up PostgreSQL

Create a database and a user (example for a local dev setup):

```sql
CREATE
DATABASE semantic_search;
CREATE
USER sse_user WITH PASSWORD 'sse_pass';
GRANT ALL PRIVILEGES ON DATABASE
semantic_search TO sse_user;
```

### 5. Run Django migrations

```shell script
python -m sse_api.manage migrate
```

### 6. (Optional) Install Milvus locally

If you don’t have a remote Milvus cluster, you can run a Docker container:

```shell script
# Milvus >= 3.0 requires the standalone deploy mode for an embedded etcd
docker run -d --name milvus-standalone \
  --security-opt seccomp:unconfined \
  -e DEPLOY_MODE=STANDALONE \
  -e ETCD_USE_EMBED=true \
  -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
  -e COMMON_STORAGETYPE=local \
  -v milvus_data:/var/lib/milvus \
  -p 19530:19530 -p 19121:19121 \
  milvusdb/milvus:v3.0.3 \
  milvus run standalone
```

Make sure the Milvus connection details match the values in `configs/milvus_config.json`.

---  

## Configuration

Configuration files live under the `configs/` directory. The most important ones are:

| File                             | Description                                                              |
|----------------------------------|--------------------------------------------------------------------------|
| `configs/milvus_config.json`     | Milvus connection, index settings, and embedding model references.       |
| `configs/aws_config.json`        | S3 credentials and bucket name (used by `AwsHandler`).                   |
| `configs/embedders.json`         | Registry of available embedding models (paths, vector size, device, `max_model_length`). |
| `configs/rerankers.json`         | Registry of cross‑encoder reranker models (paths, device, `max_model_length`). |
| `configs/generative-models.json` | Mapping of generative model names to LLMRouter instances.                |
| `configs/query-templates.json`   | Definition of query‑template grammars and per‑template metadata filters. |
| `configs/models.json`            | Denoiser and extractive‑QA models served by `sse_models` (name, path, device). |

### Django Settings

`sse_api/config/settings.py` loads configuration through the `SystemSettingsHandler` (see `sse_api/core/settings.py`). The handler
reads values from:

1. **JSON config files** (`django-config.json` by default).
2. **Environment variables** (prefixed with `ENV_`).

You can override any setting by exporting the corresponding environment variable. For example:

```shell script
export ENV_DEBUG=true
export ENV_DB_HOST=localhost
export ENV_USE_AWS=1
export ENV_USE_KC_AUTH=0
```

#### Key Django Settings

| Setting         | Source                                | Default                 |
|-----------------|---------------------------------------|-------------------------|
| `DEBUG`         | `ENV_DEBUG` or `django-config.json`   | `false`                 |
| `DATABASES`     | `ENV_DB_*` or `django-config.json`    | PostgreSQL config       |
| `MAIN_API_URL`  | Computed from `api` section in config | `/api/`                 |
| `ALLOWED_HOSTS` | `ENV_ALLOWED_HOSTS` or config         | `[]`                    |
| `MAIN_LOGGER`   | Configured via `logger` section       | Python `logging` module |

### AWS S3 Integration

The `AwsHandler` expects a JSON file (default: `configs/aws_config.json`). Example:

```json
{
  "aws": {
    "REGION_NAME": "us-east-1",
    "ENDPOINT_URL": "https://s3.amazonaws.com",
    "ACCESS_KEY_ID": "<your-access-key>",
    "SECRET_ACCESS_KEY": "<your-secret>",
    "STORAGE_BUCKET_NAME": "my-semsearch-bucket"
  }
}
```

All required fields are validated on `AwsHandler` initialization; missing values raise an `AssertionError`.

### Model Registry (`models.json`)

`semantic_search_engine/models.json` holds model metadata used by the embedding and reranker loaders. A minimal entry
looks like:

```json
{
  "denoiser": {
    "model_name": "radlab/polish-denoiser-t5-base",
    "model_path": "/opt/models/denoiser/t5-base",
    "device": "cuda:0"
  },
  "extractive_qa": {
    "model_name": "radlab/polish-qa-v2",
    "model_path": "/opt/models/qa/best_model",
    "device": "cuda:0"
  }
}
```

The two sections name the models which are **not** in the embedder / reranker
catalogs: `denoiser` is the T5 text cleaner and `extractive_qa` the
question-answering pipeline. Both are loaded by the model service —
`POST /v1/denoise` and `POST /v1/extractive_qa` — and never by the engine
itself unless it runs without the service.

You can add new models by extending the JSON and updating `embedders.json` / `rerankers.json`
accordingly.

#### `max_model_length`

Both registries may declare `max_model_length`, the largest number of tokens the model takes in:
the input text of an **embedder**, the whole `query + text` pair of a **reranker**.

- A chunk longer than the input of the embedder is truncated by the model silently, so the API
  refuses such chunking with `CHUNKING_TOO_LONG` — see *Chunking of a collection* below.
- A chunk which does not fit the pair budget of a reranker is only reported in the server log,
  because the query already occupies part of that budget and the truncation depends on its length.
- An entry without `max_model_length` is treated as unlimited, so configurations written before
  this key existed keep working.

The values are exposed by `GET embedders` / `GET rerankers` in `models_info`.

#### `query_instruction`

An **embedder** entry may declare `query_instruction`, the prefix the model
wants in front of a *query*.  Asymmetric models — `BAAI/bge-m3`,
`intfloat/multilingual-e5-*`, `google/embeddinggemma-*` — are trained with an
instruction in front of a query and without one in front of a passage, so
embedding a query exactly like a document costs retrieval quality on them.
The engine applies the prefix when it embeds a query (`MilvusHandler.search`);
an entry without the key means "no prefix", so a plain
sentence-transformer is not instructed.

### Hybrid search

A search runs **two legs** and fuses them: the vector leg (Milvus, cosine
similarity) and the full-text leg (PostgreSQL, `SearchRank`).  The fusion is
**weighted Reciprocal Rank Fusion** — each leg contributes
`weight / (k + rank)` — with the weights decided per search:

| Option (of `options`) | Default | Meaning |
|-----------------------|---------|---------|
| `dense_weight` | `0.6` | Share of the vector leg in the fusion |
| `lexical_weight` | `0.4` | Share of the full-text leg in the fusion |
| `rrf_k` | `60` | Reciprocal Rank Fusion constant |
| `rerank_max_results` | `max(50, max_results * 3)` | Candidates handed to the reranker |
| `max_chunks_per_document` | `2` | Chunks of one document in front of the others |

Only the ratio of the two weights matters, so `0.6 / 0.4` and `6 / 4` fuse the
same way.  A collection pins its own weights with
`POST set_collection_options`; a request which names no weight gets the weight
of the collection, then the default of the engine.

The two legs are **balanced**: each of them contributes `max_results * 10`
candidates to the fusion, and the document filter of the request reaches both
legs — a search restricted to one document does not spend the candidate pool
of its full-text leg on the rest of the collection.  The **cosine similarity**
of a chunk is reported in a hybrid search as well: it is a fact about the
chunk and the query, not about the leg which found it, and the document
statistics, the reranker and the RAG context keep a comparable score (a chunk
which only the text index found carries `similarity: null`).

The HNSW index of Milvus is tuned for recall: `M = 16`,
`efConstruction = 128` at the build and `ef = 200` at the query.

#### Post-retrieval: reranking, diversity, and the RAG context

The fusion decides the *candidates*; three stages decide what a reader —
or a model — actually sees.

**Contextual reranking.** When `rerank_results` is on, the cross-encoder
scores each candidate *with the name of its document in front of it*:
`Dokument: {name} | Treść: {text}` — the same shape the indexing
enrichment uses for the embedder. A chunk which does not repeat the name
of the document inside itself is still scored as a match for a query which
names that document, a regulation or a product. The default number of
candidates handed to the reranker is `max(50, max_results * 3)` (override
with `rerank_max_results` in the request or in the profile of the
collection), so a relevant chunk which ranks past the final count is still
scored.

**Diversification of the results.** A single document may not occupy the
whole answer: at most `max_chunks_per_document` chunks of one document
(default `2`, an option of the request and of the profile of a collection)
are shown in front of the chunks of the others, and a chunk of a document
which is already represented pays a fraction of the relevance range of the
answer for each of its earlier chunks (the MMR redundancy penalty, in
`engine.core.diversity`). A skipped chunk is never dropped — the list is
topped up with it — so a search with exactly `max_results` results only
reorders them. The document statistics are computed from the
undiversified hits: the mass of a document is its evidence, not a
presentation rule.

**Stitching of neighbouring chunks.** Before the generative model reads
the context, two hits of one document which follow each other in the text
(the same page with the next `text_number`, or the context attached to the
later hit being exactly the text of the earlier one — the proof of the
readers without page metadata) are joined into one continuous passage
(`stitch_adjacent_chunks` in `engine.core.search_engine`). A sentence cut
by the chunking window is not cut twice, and the tokens of the prompt go
to the answer, not to the repetition. A merged passage keeps the identity
of its first part (`text_id`, `char_start`) and the widest span it can
prove; in a conversational answer the passages — not the chunks — carry
the citation numbers.

### Environment Variables (summary)

| Variable                                                                                                | Meaning                                                     |
|---------------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| `ENV_DEBUG`                                                                                             | Turn Django debug mode on/off.                              |
| `ENV_DB_NAME` / `ENV_DB_HOST` / `ENV_DB_PORT` / `ENV_DB_ENGINE` / `ENV_DB_USERNAME` / `ENV_DB_PASSWORD` | Override PostgreSQL connection.                             |
| `ENV_USE_AWS`                                                                                           | Enable the `AwsHandler` S3 wrapper.                         |
| `ENV_USE_KC_AUTH`                                                                                       | Use Keycloak authentication (requires `rdl_authorization`). |
| `ENV_USE_OAUTH_V1_AUTH` / `ENV_USE_OAUTH_V2_AUTH`                                                       | Use OAuth v1/v2 authentication.                             |
| `ENV_USE_INTROSPECT`                                                                                    | Enable token introspection for OAuth.                       |
| `ENV_PUBLIC_API_AVAILABLE`                                                                              | Expose public API endpoints without authentication.         |
| `ENV_USE_CELERY`                                                                                        | Index in a Celery queue instead of in the upload request.    |
| `ENV_CELERY_BROKER_URL`                                                                                 | URL of the Celery broker (RabbitMQ, Redis, etc.).           |
| `ENV_CELERY_RESULT_BACKEND`                                                                             | Result backend of Celery; empty (default) keeps results out. |
| `ENV_CELERY_TASK_TIME_LIMIT`                                                                            | Hard time limit of one indexing task, in seconds (14400).   |
| `ENV_DEFAULT_LANGUAGE`                                                                                  | Default language for API responses (`pl` or `en`).          |
| `DEEPL_AUTH_KEY`                                                                                        | API key for DeepL translation service.                      |

---  

## Data Ingestion & Preparation

The engine expects **documents** to be stored in a normalized JSON/JSONL format. Two primary CLI utilities help you get
there.

### Any‑Text‑to‑JSON Converter

`any_text_to_json.py` walks a directory tree, reads plain‑text files, and emits a single JSON document (or JSONL)
containing:

- `filepath`, `relative_filepath`
- `category` (derived from folder hierarchy)
- `pages` → list of `{page_number, page_content, metadata}`
- Optional language detection, chunking, overlapping tokens, and denoising.

#### Basic usage

```shell script
python any_text_to_json.py \
  -d /path/to/raw_texts \
  -o /tmp/dataset.json
```

#### Advanced options

| Flag                                | Description                                                                                     |
|-------------------------------------|-------------------------------------------------------------------------------------------------|
| `--proper-pages`                    | Merge all texts belonging to the same logical page before chunking.                             |
| `--merge-document-pages`            | Collapse an entire document into a single page (useful for short docs).                         |
| `--clear-texts`                     | Run the radlab‑data denoiser on each chunk.                                                     |
| `--split-to-max-tokens-in-chunk N`  | Limit each chunk to *N* tokens (uses the tokenizer of the chosen embedder).                     |
| `--overlap-tokens-between-chunks M` | Overlap *M* tokens between successive chunks (must accompany `--split-to-max-tokens-in-chunk`). |
| `--check-text-language`             | Detect language with `fasttext-langdetect` and store it in metadata.                            |
| `--processes K`                     | Parallelise the pipeline with *K* worker processes.                                             |

Output format is automatically chosen: if the output file ends with `.json`, a single JSON object containing a
`"documents"` list is written; otherwise a JSONL stream is produced (one document per line).

### Doccano Export Converter

`doccano_converter.py` transforms Doccano annotation exports (JSONL) into datasets ready for **sequence classification**
or **token classification** training.

#### Sequence Classification Example

```shell script
python doccano_converter.py \
  -I /data/doccano/seq_export \
  -e .jsonl \
  --show-class-labels-histogram \
  -O ./prepared_datasets/seq/20231208 \
  --sequence-classification
```

#### Token Classification Example

```shell script
python doccano_converter.py \
  -I /data/doccano/token_export \
  -e .jsonl \
  --show-class-labels-histogram \
  -O ./prepared_datasets/token/20231208 \
  --token-classification
```

Key flags:

| Flag                            | Meaning                                                                  |
|---------------------------------|--------------------------------------------------------------------------|
| `-I / --input-dir`              | Directory with Doccano export files.                                     |
| `-e / --dataset-extension`      | File extension of source files (`.jsonl` default).                       |
| `-O / --output-dir`             | Destination directory for the prepared dataset.                          |
| `--sequence-classification`     | Produce a dataset for text‑level classification.                         |
| `--token-classification`        | Produce a dataset for token‑level labeling.                              |
| `--show-class-labels-histogram` | Print a histogram of class label frequencies (useful for sanity checks). |
| `--save-excel-annotations`      | Export label statistics to an Excel file.                                |
| `--save-iob-standard`           | Save the token‑level dataset in IOB format.                              |
| `--mapping-file`                | Optional CSV mapping from source label names to canonical names.         |

### Upload & Index Pipeline

The high‑level CLI `add_files_from_dir.py` bundles the previous steps: it uploads a directory to the **relational DB**,
runs optional preprocessing, and then triggers **semantic indexing** into Milvus.

```shell script
python add_files_from_dir.py \
  -d /path/to/texts \
  -c MyCollection \
  --clear-texts \
  --merge-document-pages \
  --split-to-max-tokens-in-chunk=200 \
  --overlap-tokens-between-chunks=20 \
  --processes=10
```

Internally the command:

1. Creates a temporary upload folder (or uses an existing `UploadedDocuments` record).
2. Calls `DirectoryFileReader` → `RelationalDBController.add_uploaded_documents_to_db`.
3. Instantiates `DBSemanticSearchController` for the target collection and indexes all resulting `DocumentPageText`
   objects.

### Indexing Queue & Progress

Indexing can run in the request which uploaded the files, or in a **Celery
queue** with **RabbitMQ** as the broker.  `ENV_USE_CELERY` (or
`"use_celery": true` in `django-config.json`) decides, and both modes execute
the same pipeline and report the same progress:

| Mode | What happens | When |
|------|--------------|------|
| `ENV_USE_CELERY=0` | The request stores the files, splits them and embeds them before it answers. | single-machine setups, no broker to run |
| `ENV_USE_CELERY=1` (default) | The request stores the files, writes an `IndexingJob` and answers at once; a worker does the rest. | anything bigger than a few documents |

**The unit of work is one document.**  `prepare_indexing_job` reads the files of
one upload, stores `Document` / `DocumentPage` / `DocumentPageText` rows and
asks for one `index_document` per document; a broken document is retried three
times and then reported as `failed` without stopping the others.  Both tasks
acknowledge late, so a killed worker loses no message.

Progress lives in the relational database, not in the result backend of Celery,
so it survives a restart of a worker and is readable from several of them at
the same time:

| Field | Meaning |
|-------|---------|
| `IndexingJob.status` | `queued` → `preparing` → `indexing` → `completed` / `partial` / `failed` |
| `IndexingJob.total_documents`, `documents_indexed`, `documents_failed`, `documents_skipped` | counters of the job, updated with `F()` expressions |
| `IndexingJob.current_document` | the document a worker is embedding right now |
| `Document.indexing_status` | `pending` / `indexing` / `indexed` / `failed` / `skipped`; `NULL` for documents indexed before this feature |

`GET api/indexing_status` reads it, by `job_id` or by `collection_name` (the
newest job of the collection), and answers with the job, its documents with
their statuses, and how many documents of the collection are still waiting.
The upload endpoints answer with the same job under `indexing_job`, plus
`"async": true` when the work was only queued.

```shell
curl -H "Authorization: Token $TOKEN" \
  "$HOST/api/indexing_status?collection_name=MyCollection"
```

```json
{"status": true, "body": {
  "job": {"id": 12, "status": "indexing", "total_documents": 30,
           "documents_indexed": 12, "documents_failed": 1,
           "documents_pending": 17, "percent": 43,
           "current_document": "regulation.pdf", "finished": false},
  "documents": [{"id": 41, "name": "regulation.pdf", "indexing_status": "indexed"}],
  "pending_documents": 17}}
```

**Running it** (docker compose keeps the queue behind a profile, so a stack
without `ENV_USE_CELERY=1` is untouched):

```bash
# .env: ENV_USE_CELERY=1 — broker, user and password have localhost defaults
docker compose --profile indexing up -d     # api + worker + rabbitmq

# ... or locally with run.sh, which needs no extra configuration on localhost:
./run.sh infra    # PostgreSQL + Milvus + RabbitMQ (127.0.0.1:5672, UI 15672)
./run.sh worker   # the indexing worker in the foreground
./run.sh start    # the API (gunicorn); with ENV_USE_CELERY=1 a worker starts with it
./run.sh status   # containers, worker, ports 5471/19530/19121/5672/8271
./run.sh down     # stops EVERY SSE process (worker, API server) and removes the containers;
                    # the data volumes are kept
./run.sh clean    # containers + volumes (postgres_data, milvus_data, rabbitmq_data) — deletes the data

# ... or the worker by hand, with the dependencies of the API installed:
celery -A sse_api.config worker -Q indexing -l INFO
```

**The pool of the worker is `solo`** (`CELERY_WORKER_POOL`, the default of
`run.sh` and of `docker compose`).  Reading the uploaded files runs in a
`multiprocessing.Pool` of its own, while the tasks of a `prefork` worker are
daemonic children, which Python does not allow to have children of their own:
such a worker answers `AssertionError: daemonic processes are not allowed to
have children` instead of indexing anything.  A job which still lands on a
daemonic process reads its files in one process, with a warning, rather than
failing.

The embedder of a collection is loaded once per worker process, so
`CELERY_CONCURRENCY` is a question of memory; keep it at 1 unless every process
can hold its own model.  A worker killed for good leaves its job running;
`python -m sse_api.manage reset_stale_indexing_jobs` closes everything which is
still running after an hour (`--minutes`, `--dry-run`).

### Files of the uploads

The files which the documents were indexed from live below the upload
directory of the engine (`upload_sse/<organisation>/<user>/<collection>/<upload>`),
and their paths are the `Document.path` columns.  An upload may ask for them
back as soon as their embeddings are safely stored, with one option:

```json
{"clear_text": true, "check_text_lang": true, "...": "...",
 "delete_files_after_indexing": true}
```

| Option | Default | What it does |
|--------|---------|--------------|
| `delete_files_after_indexing` | absent (the files stay) | The file of every document of the call disappears from the disk once its document is through with indexing |

* The option is written into `IndexingJob.indexing_options` together with the
  rest of the options of the call, which is how a worker of the queue — which
  knows nothing about the request — learns about it.
* **`indexed` and `skipped` remove the file**, **`failed` keeps it**: the file
  of a document whose embeddings are not in the vector database is the only
  thing a retry can still work on.
* The removal happens per document, in `run_index_document`, in both modes
  (inside the request and in the queue), and a directory is removed only when
  its last file is gone.
* A problem with the disk is written into the log and never fails the job.
* `delete_files_after_indexing` is optional in `indexing_options`, unlike the
  five cleaning switches, so a client which does not know it keeps working.

---  

## Semantic Indexing (Milvus)

### Embedding & Reranking Models

The system supports **dynamic model loading** via the JSON registries in `configs/embedders.json` and
`configs/rerankers.json`. Each entry contains:

```json
{
  "name": "sentence-transformers/all-MiniLM-L6-v2",
  "path": "/opt/models/all-MiniLM-L6-v2",
  "vector_size": 384,
  "device": "cuda:0"
}
```

- **Embedders** produce dense vectors for each text chunk.
- **Rerankers** (cross‑encoders) optionally re‑score the top‑K retrieved vectors using a second model, improving
  relevance.

### Indexing Scripts

| Script                          | Description                                                                                     |
|---------------------------------|-------------------------------------------------------------------------------------------------|
| `index_collection_to_milvus.py` | Indexes all `DocumentPageText` objects from a relational collection into a Milvus collection.   |
| `index_to_milvus.sh`            | Convenience wrapper that sets the index type (`HNSW` or `IVF_FLAT`) and runs the Python script. |
| `index_to_postgresql.sh`        | Uses `add_files_from_dir.py` to ingest raw files and then indexes them.                         |

All scripts accept the following arguments (common to both):

- `--from-collection` – name of the **relational** collection containing the raw chunks.
- `--to-collection` – name of the **Milvus** collection that will be created.
- `--chunk-type` – the `text_chunk_type` field used to differentiate between plain, cleaned, or overlapped chunks.
- `--index-name` – one of the supported Milvus index types (`HNSW`, `IVF_FLAT`).

> **Note:** The Milvus handler automatically creates the collection if it does not exist, using the embedding dimensions
> defined in the model registry.

---  

## Search API

The REST API follows a **versioned** pattern (`/api/vX.Y/…`). All endpoints are defined in the Django `urls.py` files of
each app.

### REST Endpoints

| Method | URL (example)                  | Description                                                                     |
|--------|--------------------------------|---------------------------------------------------------------------------------|
| `POST` | `/api/new_collection/`         | Create a new document collection (embedder, reranker, index type, chunking).    |
| `GET`  | `/api/collections/`            | List collections visible to the user, with the counters of their documents.      |
| `POST` | `/api/upload_and_index_files/` | Upload files (multipart) and trigger indexing.                                  |
| `POST` | `/api/add_and_index_texts/`    | Index raw texts (no file, `texts[]`) into a collection.                          |
| `POST` | `/api/search_with_options/`    | Perform a **Hybrid Search** (vector + text) with rich filtering options, in one collection (`collection_name`) or in several of them (`collection_names`, see [Searching several collections](#searching-several-collections)). |
| `POST` | `/api/update_knowledge_quality/` | Owner-only monotonic knowledge quality counters; updates existing document metadata without re-embedding. |
| `POST` | `/api/generative_answer/`      | Generate a RAG answer for a previously stored query response (optionally with numbered `citations`). |
| `POST` | `/api/rewrite_query/`          | Rewrite a follow-up question into a standalone retrieval query.                 |
| `GET`  | `/api/question_templates/`     | List available query‑template collections.                                      |
| `GET`  | `/api/filter_options/`         | Filter metadata for UI drop‑downs (URLs, categories, `chunking_defaults`).      |
| `GET`  | `/api/embedders/`              | Configured embedders: names and `models_info` (vector size, `max_model_length`).|
| `GET`  | `/api/rerankers/`              | Configured rerankers: names and `models_info` (`max_model_length` of a pair).   |
| `GET`  | `/api/categories/`             | List distinct categories present in a collection.                               |
| `GET`  | `/api/documents/`              | List document names within a collection (used for UI selectors).                |
| `GET`  | `/api/document_content/`       | Whole text of one document (preview), page by page (`truncated`, `next_page`); with `text_id` only the chunk's page plus a `highlight` of the chunk.   |
| `GET`  | `/api/indexing_status/`        | Progress of the indexing of a job (`job_id`) or of a collection.                |
| `POST` | `/api/delete_texts/`           | Delete text chunks (`chunk_ids[]`) from PostgreSQL and their vectors from Milvus.|
| `POST` | `/api/delete_documents/`       | Delete documents (`documents[]` names and/or `document_ids[]`) with their pages and chunks. |
| `POST` | `/api/delete_collection/`      | Delete the whole collection with all of its content from both databases.        |
| `POST` | `/api/set_documents_use_in_search/` | Enable/disable documents in the search (`use_in_search` flag).              |
| `POST` | `/api/set_collection_options/` | Set the search / RAG profile of a collection (`search_options`, `generation_options`, `generative_model`). |
| `GET`  | `/api/search_history/`           | Search history of the authenticated user (optionally one query by id), each entry with its `created_on`. |
| `GET`  | `/api/get_search_history/`       | A single search history entry by its id.                                    |
| `POST` | `/api/delete_search_history/`    | Delete stored queries (`query_ids[]` and/or `query_response_ids[]`) with their responses, answers and RAG states. |
| `GET`  | `/api/chats/`                  | Retrieve all chats for the current user.                                        |
| `POST` | `/api/add_user_message/`       | Append a user message to a chat, optionally run RAG and return assistant reply. |
| `POST` | `/api/save_chat/`              | Mark a chat as saved and optionally set it to read‑only.                        |
| `POST` | `/api/new_chat/`               | Create a chat, optionally scoped to one (`collection_name`) or several collections (`collection_names`). |
| `POST` | `/api/delete_chat/`            | Delete chats (`chat_id` / `chat_ids[]`) with their messages and RAG states.      |
| `GET`  | `/api/get_chat_by_hash/`       | Retrieve a saved chat by its hash (read‑only), with `collection_names` and `multi_collection_mode` when the chat is scoped to several collections. |

All endpoints require an **Authorization** header (`Token <jwt>`), unless `ENV_PUBLIC_API_AVAILABLE` is set.

### Deleting content

The three deletion endpoints accept `POST` and always touch **both** databases:
the relational rows are removed first, the embeddings of the removed texts
afterwards, and the files which the documents were indexed from last.

| Endpoint | Parameters | Removed |
|----------|------------|---------|
| `/api/delete_texts/` | `collection_name`, `chunk_ids[]` | Text chunks (and the pages left without any chunk) |
| `/api/delete_documents/` | `collection_name` and `documents[]` and/or `document_ids[]` | Documents with their pages, text chunks and files |
| `/api/delete_collection/` | `collection_name` | Collection, its documents, pages, text chunks and files, and the Milvus collection |

Answers look like:

```json
{
  "status": true,
  "body": {
    "deleted": {"texts": 128, "pages": 12, "documents": 3},
    "deleted_vectors": 128,
    "dropped_collection": false,
    "not_found": ["missing.pdf"],
    "deleted_files": 3,
    "file_errors": []
  }
}
```

* A collection may be deleted only by its **owner** — a collection which is merely shared with the
  groups of the user organisation is reported as `COLLECTION_NOT_FOUND`.
* Vectors are matched through the `metadata` field written during indexing
  (`external_text_id`, `external_document_id`), so re-indexing is never required for a deletion.
* Chats and search history referencing a deleted collection are removed with it, because their
  foreign keys are protected against cascading deletion.
* Content which other rows still reference is refused with `DELETE_PROTECTED`, and identifiers
  which match nothing with `DOCUMENT_NOT_FOUND` / `CHUNK_NOT_FOUND`. Names or ids which do not
  exist are additionally listed in `not_found`.
* **The files of the uploads** (`Document.path`, below the upload directory of the engine) go
  with them: `deleted_documents` and `delete_collection` report how many disappeared in
  `deleted_files`, and a file which could not be removed (a read-only mount, a file deleted by
  hand) is only listed in `file_errors` — a problem with the disk never fails a deletion.
  Only the paths inside the upload directory may be removed, and a directory disappears only
  when its last file is gone, so nothing of another collection is ever touched. Removing chunks
  (`delete_texts`) never removes a file: the rest of the document is still in the databases.

### Deleting the search history

`POST delete_search_history` removes the queries of the authenticated user.  The
entries are addressed with the identifiers which the history endpoints serve, and
at least one of them is required:

| Parameter | Meaning |
|-----------|---------|
| `query_ids[]` | The `query_id` of a query |
| `query_response_ids[]` | The `query_response_id` of a response |
| `query_id`, `query_response_id` | The same, a single id |

The responses, the generated answers and the RAG states of the chats which
reference the queries are removed with them; nothing of the collections
themselves is touched.  The `state` of a chat message is **detached** rather than
removed, so a message keeps its life and only loses the reference to the deleted
RAG state.

```json
{
  "status": true,
  "body": {
    "deleted": {"answers": 1, "responses": 2, "queries": 2, "rag_states": 1},
    "not_found": {"query_ids": [99], "query_response_ids": []}
  }
}
```

Only the history of the authenticated user can be deleted — an identifier of
another user is reported in `not_found` and stays untouched.  A request whose
identifiers match nothing at all fails with `QUERY_NOT_FOUND`, history which other
rows still reference with `DELETE_PROTECTED`, and a request without any identifier
with `INVALID_PARAMS`.  `DELETE` is accepted as an alias of `POST`.

### Document visibility

`POST set_documents_use_in_search` enables or disables documents of a collection in the
search, i.e. sets the `use_in_search` flag of the `Document` rows. Documents are addressed by
their names (`documents[]`) and/or by their ids (`document_ids[]`); `use_in_search` defaults
to `false`, so the call deactivates them. Only the **owner** of the collection may change its
documents.

```json
{
  "status": true,
  "body": {
    "updated_documents": 1,
    "updated_vectors": 128,
    "use_in_search": false,
    "not_found": []
  }
}
```

Deactivation is reversible and **nothing is removed**: the pages, the text
chunks and the embeddings of a disabled document stay in both databases, so
the document may be enabled again (with `use_in_search: true`) without any
re-indexing.  The embeddings are not deleted either — their `is_active` flag
in Milvus follows the relational one, so the state is consistent for **every
consumer** of the vector collection, not only for the search of this engine.
While disabled, its chunks are not returned by `search_with_options` —
neither from the vector search nor from the full-text side.

### The profile of a collection

`POST set_collection_options` saves the **search** and the **RAG** profile of
a collection, so a client does not have to repeat the same parameters in
every request.  A call changes exactly the keys it sends, and only the
**owner** of the collection may change it:

```json
{
  "collection_name": "my-collection",
  "search_options": {
    "max_results": 15,
    "hybrid_search": true,
    "dense_weight": 0.6,
    "lexical_weight": 0.4,
    "rrf_k": 60,
    "min_similarity": 0.35,
    "rerank_max_results": 80,
    "max_chunks_per_document": 2
  },
  "generation_options": {
    "generative_model": "google/gemma-4-12b-it",
    "temperature": 0.2,
    "repetition_penalty": 1.1,
    "top_p": 0.9,
    "top_k": 40,
    "typical_p": 0.95,
    "max_new_tokens": 2048
  }
}
```

`generative_model` is accepted alone (without `generation_options`) when only
the model of the collection is to change.  The answer is the profile read
back, completed with the defaults of the engine:

```json
{
  "status": true,
  "body": {
    "collection_name": "my-collection",
    "default_search_options": {"max_results": 15, "hybrid_search": true, "...": 0},
    "default_generation_options": {"generative_model": "google/gemma-4-12b-it", "...": 0},
    "default_generative_model": "google/gemma-4-12b-it"
  }
}
```

The profiles are also part of `GET collections` (`default_search_options` and
`default_generation_options` of every collection), so a client can prefill a
form from what the collection already uses.

The endpoints fall back to the profile of the collection:

* `search_with_options` — every option a request does not declare is read
  from the collection (request value → collection → default of the engine);
* `generative_answer` and the RAG of the chat — the answer is generated with
  the model and the sampling parameters the collection saved, unless the
  request names its own; a collection without a pinned model answers with
  the model of the request or the default of the router.

The sampling parameters accept the aliases `rep_penalty`, `topp`, `topk`,
`typicalp` and `max_tokens`, and are checked against their ranges
(`temperature` 0–2, `repetition_penalty` 0.1–10, `top_p` and `typical_p`
(0, 1], `top_k` and `max_new_tokens` positive integers, weights in 0–1).

### Counters of a collection

`GET collections` answers with every collection and how many documents it
holds, so a client does not have to call `GET documents` once per collection:

```json
{
  "status": true,
  "body": {
    "collections": [
      {
        "id": 12,
        "name": "Regulations",
        "display_name": "Company regulations",
        "description": "...",
        "created_on": "2026-10-24T18:28:11.402Z",
        "metadata_json": {"chunking": {"max_tokens_in_chunk": 500, "number_of_overlap_tokens": 0}},
        "document_count": 128,
        "active_document_count": 120
      }
    ]
  }
}
```

| Field | What it counts |
|-------|----------------|
| `document_count` | Every document of the collection, deactivated ones included |
| `active_document_count` | The documents which take part in the search (`use_in_search=True`) |

Both counters are calculated **in the database**, one query for the whole
answer (`RelationalDBController.with_document_counts`), and they follow the
visibility of the collection: a document is counted for every user who may see
its collection.  `document_count - active_document_count` is what a UI can show
as deactivated, and `active_document_count` is what `GET documents` lists by
default.

### Chunking of a collection

How the texts of a collection are split into chunks is decided **once**, when the collection is
created, so that one collection does not drift between uploads:

| Where | What |
|-------|------|
| `POST new_collection/` | optional `chunking` (`{"max_tokens_in_chunk": 500, "number_of_overlap_tokens": 64}`) and `strict_chunking`; the answer reports both |
| `POST upload_and_index_files/`, `POST add_and_index_texts/` | `max_tokens_in_chunk` / `number_of_overlap_tokens` of `indexing_options` are optional — without them the settings of the collection are used |
| `GET collections/` | every collection carries `metadata_json`, i.e. its `chunking` and `strict_chunking` |
| `GET filter_options/` | `chunking_defaults` — the values a UI form can be prefilled with |
| `GET embedders/`, `GET rerankers/` | `models_info` with `max_model_length`, the ceiling of `max_tokens_in_chunk` |

`resolve_chunking` (`data/controllers/chunking.py`) applies, in this order:

1. A request which declares the values wins; the collection is not rewritten.
2. Otherwise the settings of the collection are used.
3. When neither side declares anything, the global defaults (400 tokens, 60 tokens of overlap) are used
   **and remembered on the collection**, so the next call does not have to pass anything.
4. A collection created with `strict_chunking: true` refuses indexing options which differ from
   its own — `CHUNKING_MISMATCH` (`000006_DATA`).
5. A chunk longer than `max_model_length` of the embedder of the collection is refused with
   `CHUNKING_TOO_LONG` (`000005_DATA`) — a longer text would be truncated by the model without
   any warning. `number_of_overlap_tokens` always has to stay inside `[0, max_tokens_in_chunk)`.

Chunk sizes are not frozen: a collection *may* hold chunks of several lengths (the vectors stay
comparable, only the thresholds and the context windows get fuzzier), which is why a request may
override the settings at all. The hard invariant of a collection is its embedder, its vector size
and the distance metric. What is already in the database can be audited with

```shell script
python -m sse_api.manage check_collection_chunking --verify
python -m sse_api.manage check_collection_chunking --fix --dry-run
```

`--verify` reports the settings of every collection and measures the stored chunks with the
tokenizer of the embedder, pointing at the chunks longer than declared. `--fix` repairs the
**declarations** (defaults bound onto a collection which has none, a chunk clamped to the input
of the embedder, an impossible overlap corrected) and `--dry-run` only shows that plan. No text
is ever re-split: chunks which are already in the database can be corrected by indexing them
again, and `--collection NAME` / `--limit` / `--json` select and format the report.

### What the embedder sees

A chunk on its own does not know which document it comes from, and a query
naming that document never reaches it. Before a chunk is embedded, indexing
prepends a small **context header** to it
(`data/core/context_enrichment.py`):

```text
Dokument: regulamin-stypendia.pdf | Kategoria: finanse | Ścieżka: docs/2024 | Sekcja: Wnioski

Wnioski należy składać do 30 kwietnia każdego roku w sekretariacie.
```

* the header carries the **name** of the document, its **category**, the path
  it was read from and the **section** of the chunk (a Markdown heading or a
  short title line of the chunk itself), and is cut at 400 characters, so a
  pathological document name cannot outgrow the text it explains;
* the header is for the **embedder only** — PostgreSQL keeps the raw text,
  the API displays the raw text, the reranker builds its own candidate, and
  re-indexing an already enriched text never stacks a second header on it;
* a chunk reaches the index from **40** characters on
  (`MIN_CHUNK_CHAR_LEN` in `engine/core/constants.py`), so short definitions,
  single legal articles and price-list positions are no longer dropped.

`split_text_respecting_structure()` (same module as the chunking settings)
splits a text without cutting a sentence, a Markdown table or a fenced code
block: paragraphs, code fences and tables are the units which are packed into
chunks, and a unit longer than a chunk is cut on a paragraph, then a line,
then a sentence boundary.

Collections indexed before the header existed keep their vectors as they are;
they profit from the enrichment after their texts are indexed again.

### Search Options & Filters

The `search_with_options` endpoint expects a JSON payload with:

```json
{
  "collection_name": "MyCollection",
  "collection_names": ["MyCollection"],
  "query_str": "Jakie są najnowsze regulacje podatkowe?",
  "options": {
    "hybrid_search": true,
    "max_results": 20,
    "categories": [
      "Prawo",
      "Finanse"
    ],
    "documents": [
      "regulacje_2023.pdf"
    ],
    "relative_paths": [
      "/2023/"
    ],
    "templates": [
      1,
      5
    ],
    "only_template_documents": false,
    "max_results": 40,
    "min_similarity": 0.5,
    "rerank_results": true,
    "return_with_factored_fields": false,
    "relative_path_contains": [
      "https://gov.pl"
    ],
    "metadata_filters": [
      {
        "operator": "eq",
        "field": {
          "metadata_json.type": "regulation"
        }
      }
    ],
    "use_and_operator": true
  }
}
```

#### Keywords and lexical matching

`options.keywords` optionally replaces `query_str` **only in PostgreSQL full-text
search**. It does not add a third retrieval branch or change the embedding or
reranker question. `options.keywords_match` accepts exactly `"and"` or `"any"`:

- omitted or `"and"`: all keyword entries must match (AND);
- `"any"`: at least one keyword entry must match (OR).

Other values, including `"all"`, `"or"`, `"AND"` and `null`, are rejected as invalid
API input. The default remains AND for backward compatibility. Keyword matching
is enforced with the FTS boolean match operator before applying `SearchRank`.
Each entry is parsed as a **plain** PostgreSQL query, not raw `tsquery` syntax:
`["pool timeout", "TypeError"]` with `"any"` means `(pool AND timeout) OR TypeError`
after language-dependent tokenization and normalization. Punctuation, stop words
and paths are processed by PostgreSQL; keywords are not exact-string/path filters.
Use a single-word entry per alternative if OR between individual words is desired.

```json
{
  "collection_name": "MyCollection",
  "query_str": "Fix timeout when acquiring an async database connection",
  "options": {
    "hybrid_search": true,
    "keywords": ["ConnectionTimeoutError", "acquire", "pool"],
    "keywords_match": "any",
    "rerank_results": true,
    "max_results": 15
  }
}
```

| Options | Vector branch | FTS branch | Merge |
|---|---|---|---|
| Hybrid, keywords omitted/empty | `query_str` | `query_str`, historical plain query | RRF |
| Hybrid, keywords, mode omitted/`and` | `query_str` | keyword entries joined by AND | RRF |
| Hybrid, keywords, mode `any` | `query_str` | keyword entries joined by OR | RRF |
| `hybrid_search: false` | `query_str` | Not run; keywords/mode have no search effect | No RRF |

The two branches contribute equally to RRF. If reranking is enabled, the
cross-encoder subsequently ranks merged candidates against `query_str`.
Without nonempty keywords, `keywords_match` does not alter the historical plain
FTS query. Validation of the enum still applies, even when hybrid search is off.

`query_str` is persisted in `UserQuery.query_str_prompt`; supplied `keywords`
and `keywords_match` are persisted in the existing JSON `UserQuery.query_options`.
No database schema migration is needed. In the Python client, use the updated
`SearchOptions(keywords=[...], keywords_match="any")`, or pass an options mapping.
`keywords_match` is independent of `use_and_operator`, which combines document
filter families, not lexical terms.

Key concepts:

- **Categories** – map to the `category` field of `Document`.
- **Templates** – IDs of `QueryTemplate` objects; the system will filter documents that satisfy the template’s
  `data_filter_expressions`.
- **Metadata filters** – low‑level JSON‑logic style filters (`in`, `eq`, `gt`, `hse`, …) applied directly on the
  `metadata_json` column.
- **`use_and_operator`** – determines whether multiple filter lists are intersected (`true`) or unioned (`false`).
- **`min_similarity`** – cosine similarity cutoff for the vector search (default `0.5`); hits scoring
  below this value are dropped, so a query can legitimately return zero results.

The response contains:

- `stats` – aggregated per‑document statistics. Every chunk score is first
  normalized onto `[0, 1]` (cosine similarity, RRF value or reranker logits
  depending on the pipeline) before the document weights are computed:

  | key | meaning |
  | --- | --- |
  | `score` | mean of the raw chunk scores (original metric, e.g. cosine) |
  | `score_normalized` | mean chunk relevance normalized to `[0, 1]` |
  | `score_weighted` | document mass – `score_normalized * max(1, log2(1 + hits) * log2(1 + pages_count))` |
  | `score_weighted_scaled` | share of the total mass; all shares sum up to `1.0` |
  | `weight_normalized` | mass relative to the best document (best = `1.0`) |

  The evidence factor saturates logarithmically on both the number of hits
  and the number of pages: a hundred-page manual with marginal hits no
  longer drowns a one-page note which answers the question exactly.

  The cumulative `score_weighted_scaled` of the top documents drives
  `percentage_rank_mass` in the generative options, so it stays a proper
  percentage of the total relevance mass.
  `stats` also carries `similarity`, the mean cosine similarity of the
  document's hits over the chunks the vector leg returned (``null`` when no
  hit of the document has a cosine, see below).
- `detailed_results` – list of matching chunks with left/right context.
  Each chunk has:
  - `score` – the score that **ordered** the results. Its meaning depends on
    the pipeline and is reported in `results.score_scale`:

    | `score_scale` | `score` is |
    | --- | --- |
    | `cosine` | cosine similarity of the vector search (`hybrid_search` off) |
    | `rrf` | weighted Reciprocal Rank Fusion value from the hybrid search (small, around `dense_weight / (rrf_k + rank)` per list) |
    | `reranker` | cross-encoder logit |

    So a well-matched chunk of a hybrid search may show `score: 0.03` — that
    is a top fused rank, not a low similarity.
  - `score_normalized` – the same relevance on the `[0, 1]` scale,
    comparable across pipelines;
  - `similarity` – cosine similarity of the chunk. The cosine is a fact
    about the chunk and the query, not about the leg which found it, so it
    survives the fusion of a hybrid search; only a chunk which the
    full-text leg alone found carries `null`.
  - `text_id` / `document_id` – identifiers of the chunk and its document, the
    same `text_id` `document_content` takes to open the chunk;
  - `char_start` / `char_end` – position of the chunk in the preview page of
    `document_content`: zero-based Unicode code points with an exclusive end,
    relative to `pages[].content` (not byte offsets, not JavaScript UTF-16
    indices). `null` when the location cannot be reproduced.
- `score_scale` – which of the above scales the `score` values use.
- `detailed_results` – list of matching chunks with left/right context.
- `structured_results` – optional structured output generated by a template that requests it.
- `template_prompts` – any system prompts extracted from the used templates (useful for LLM instruction).

### Searching several collections

`POST search_with_options` answers for **one or several collections at once**.
`collection_name` still names one collection and keeps the traditional
response; `collection_names` takes a list (a JSON-encoded list in a form body,
a single unquoted name is read as a one-item list).  Every collection of the
selection is checked against the organisation user — a name the caller may not
read refuses the whole request with `COLLECTION_ACCESS_DENIED` instead of
quietly shrinking the scope.

```json
{
  "collection_names": ["hr", "finance"],
  "query_str": "Ile dni urlopu przysługuje pracownikowi?",
  "options": {"max_results": 10, "multi_collection_mode": "global_limit"}
}
```

`options.multi_collection_mode` (also accepted as a top-level form field)
selects the aggregation:

| Mode | Result |
|------|--------|
| `global_limit` (default) | the hits of every collection are ranked together and cut off at `options.max_results`; the RAG context does not grow with the number of collections |
| `per_collection` | every collection contributes up to `options.max_results` hits, so `N` collections can return `N × max_results` |

- **Provenance** — every hit carries `collection_name`,
  `collection_display_name` and `original_document_name`, and its
  `document_name` is prefixed with the collection it came from
  (`[Kolekcja B] doc_b1.pdf`), so two collections may hold a document of the
  same file name without the citations becoming ambiguous.  A
  single-collection search is tagged with its provenance too, but keeps the
  plain document names.
- **Comparable scores** — raw scores are not comparable between collections
  (cosine similarity, RRF values and full-text scores are different scales),
  so the global cut ranks by `score_normalized`, the relevance each
  collection mapped onto `[0, 1]`, with `score` and `rerank_score` as
  fallbacks.
- **`stats`** are restricted to the documents which survived the cut and
  `score_weighted_scaled` is recomputed globally, so the shares still sum up
  to `1.0` and `percentage_rank_mass` of the generative options stays a
  proper percentage.
- **Search options of several collections are merged.**  One collection is
  searched with its saved profile plus the request options (a value sent
  with the request wins).  For several collections the settings of *every*
  collection (its profile over the global defaults — exactly what it would
  be searched with on its own) are compared parameter by parameter and,
  where they differ, the **larger** (more permissive) value wins:
  `max_results`, `rerank_max_results`, `rrf_k`, `max_chunks_per_document`,
  `dense_weight` and `lexical_weight` by `max`; `hybrid_search`,
  `rerank_results` and `return_with_factored_fields` by OR; `keywords` by
  union.  The two cutoffs keep the permissive reading: `min_similarity`
  takes the smaller value (and none if some collection has none), and
  `lexical_only` holds only if every collection asks for it.  The request
  options go on top, so an explicit `max_results` still decides.  All
  collections are searched with the same merged tuning, which is stored in
  `UserQuery.query_options["merged_search_options"]`.
- **Scope filters stay per collection** (`categories`, `documents`,
  `documents_names`, `relative_paths`, `relative_path_contains`,
  `metadata_filters`, `metadata_filter_groups`, `templates`,
  `only_template_documents`, `use_and_operator`) and never take part in
  that merge.  A flat filter applies to every collection, and
  `options.collection_search_options` names different filters for
  different collections — each one limits only the documents of its own
  collection (a collection without an entry keeps the flat filter, or the
  default categories pinned in its profile).  Entries accept scope filters
  only; a tuning knob inside one is refused.

  ```json
  {
    "collection_names": ["hr", "finance"],
    "query_str": "Ile dni urlopu przysługuje pracownikowi?",
    "options": {
      "multi_collection_mode": "per_collection",
      "collection_search_options": {
        "hr": {"categories": ["Regulaminy"]},
        "finance": {"categories": ["Umowy"], "documents": ["umowa-2026.pdf"]}
      }
    }
  }
  ```
- The whole selection and the mode are stored in `UserQuery.query_options`
  (the `UserQuery` row belongs to the first collection, the schema has a
  single collection FK), and `search_history` / `get_search_history` answer
  with `collection_names` and `multi_collection_mode` next to
  `collection_name`.  The per-collection `score_scale` is reported as
  `collection_score_scales`.
  The **answer** of a merged search repeats the selection and the mode in
  `results` (`collection_names`, `multi_collection_mode`), next to
  `collection_score_scales`, so a client can read back which collections one
  answer merged instead of remembering what it asked for.
- A **generative answer** over several collections is forced into the
  numbered RAG mode: a citation instruction for a multi-collection context is
  appended to the system prompt, the answer carries `[1]`, `[2]`… and
  `citations` list the number, collection, document and page of every source.
  An older answer written with the legacy `[[Kolekcja: X] dokument.pdf]`
  style still gets a source list, derived from the same chunks that built the
  context.

The chat endpoints take the same two parameters (`new_chat`,
`add_user_message`), remember the selection in the search options of the
chat, and answer `get_chat_by_hash` with the scope of the chat.

### Query Templates & Grammar

Query templates are defined in `configs/query-templates.json`. They consist of:

- **Grammar** – token set and alphabet used to generate natural‑language queries.
- **Data connector** – static key‑value pairs that must match `Document.metadata_json`.
- **Data filter expressions** – dynamic Python expressions evaluated against document metadata (e.g., date range
  checks).
- **Structured response flag** – when `true`, the engine extracts specified fields from the document metadata and
  returns them alongside the text snippets.

The `QueryTemplateController` automatically validates a document against its grammar (`use_document_in_sse`) and filter
expressions (`use_document_in_sse`), ensuring only relevant documents participate in the search.

---  

## Conversational RAG (Chat) Service

The **Chat** app adds a conversational layer on top of the semantic search engine. It stores chat history, supports
content supervision, and integrates with generative models.

### Chat Lifecycle

1. **Create a new chat** – `POST /api/new_chat/` (optional `collection_name` or `collection_names[]`, `multi_collection_mode` and search options; the selection is saved on the chat).
2. **Send a user message** – `POST /api/add_user_message/` with `chat_id`, `user_message`, and generation options.
3. **System processes the message**:
    - Detects whether the message is a RAG query (`user_msg_is_rag_question` flag).
    - Optionally extracts an explicit question (`pytanie:`) and/or instruction.
    - Runs the **semantic search** using the collections linked to the chat (all of them for a multi-collection chat, or the global default).
    - If `use_rag_supervisor` is enabled, the system creates a `RAGMessageState` linking the query, response, and
      generated answer.
    - If `use_content_supervisor` is enabled, URLs in the user text are fetched and their content added to the prompt.
4. **Generate assistant response** – either via a local or cloud, with optional translation via DeepL.
5. **Persist messages** – `Message` objects store role (`user`, `assistant`, `system`), text, timestamps, and optional
   `MessageState`.

All chats are tied to an `OrganisationUser` for permission checks. The `read_only` flag prevents further message
addition.

### RAG memory and citations

The RAG path keeps a memory of the conversation so a follow-up can build on
the previous answers:

- The previous questions **and** answers are passed to the generator as
  `historical_messages` (bounded by `rag_history_max_turns`, default 8, and
  `rag_history_max_chars`, default 24000, full turns only).
- A follow-up question is rewritten into a standalone retrieval query through
  the router (`use_intelligent_query_rewrite`, on by default; the model comes
  from `query_rewrite_model`, then `LLM_ROUTER_QUERY_REWRITE_MODEL`, then
  `generative_model`); on any rewrite failure the original question is
  searched. The query actually searched is returned as `rewritten_query`.
- Sources are numbered per chat (`system_prompt_with_enumerated_documents`,
  on by default): every fragment has a number `[n]` independent of the document
  name, and the number-to-fragment map (`text_id`, `document_id`,
  `page_number`, `char_start`, `char_end`, text) is returned as `citations`,
  stored with the answer, and rehydrated from the database for later turns.
- Short commands such as “make it a table”, “shorten” or “translate”
  (or an explicit `history_only: true`) skip the search and reuse the
  previous sources; the reply reports `answer_source: "history"` (otherwise
  `"rag"`, or `"llm_fallback"` when no answer was stored).
- A change of collection or search scope stops reusing turns from another
  scope; deleted, disabled or changed sources are not used again.  A chat
  scoped to several collections keeps its memory while the query lands in any
  of them, and two selections of the same collections — differing only in
  order or duplicates — are one scope.

### Content Supervisor

Implemented in `ChatController._prepare_content_supervisor_state`. It uses **radlab_content_supervisor** to:

- Detect URLs (`URLRegexProcessor`).
- Fetch remote content (HTML) and store it in `ContentSupervisorState.www_content`.
- Append fetched snippets to the user message before sending it to the LLM.

This feature is useful for **dynamic knowledge retrieval** (e.g., fetching the latest news article).

### Generative Model Integration

The `GenerativeModelController` orchestrates calls to:
**model APIs** – defined in `configs/generative-models.json` with custom endpoints (`/generate`).

Both paths support:

- **Generation options** (`top_k`, `temperature`, etc.).
- **System prompt** – static instruction that can be injected from a query template.
- **Answer translation** – using Deepl if `translate_answer` is true and a key is present.

Generated answers are stored in `UserQueryResponseAnswer` and can be rated via the `SetRateForQueryResponseAnswer`
endpoint.

---  

## Python Client (`sse_lib`)

`sse_lib/` is a standalone, pip-installable wrapper around the REST API of this repository. It is a deliberately thin
layer: the Django controllers, views and serializers stay as they are, and the library only turns Python calls into
those HTTP endpoints (and their JSON answers into small dataclasses). Its single runtime dependency is `requests`.

```bash
pip install ./sse_lib
```

```python
from sse_lib import SSEClient, SearchOptions, GenerativeOptions

with SSEClient("http://localhost:8271", token="...") as client:
    client.create_collection(
        "my_docs",
        "My Documents",
        "Test collection",
        embedder="radlab/polish-bi-encoder-mean",
        reranker="radlab/polish-cross-encoder",
        index_type="HNSW",
    )
    client.upload_files(
        "my_docs",
        ["invoice.pdf"],
        max_tokens_in_chunk=128,
        number_of_overlap_tokens=0,
    )
    client.index_documents(
        "my_docs",
        ["Some text to index."],
        category="Notes",
        max_tokens_in_chunk=128,
        number_of_overlap_tokens=0,
    )

    client.set_collection_options(
        "my_docs",
        search_options={"max_results": 20, "dense_weight": 0.6, "lexical_weight": 0.4},
        generative_model="radlab/pLLama-3-8B-DPO-L",
    )

    found = client.search("my_docs", "data retention policy", SearchOptions(max_results=20))
    answer = client.generate_answer(
        found.query_response_id,
        GenerativeOptions(
            generative_model="radlab/pLLama-3-8B-DPO-L",
            percentage_rank_mass=40,
        ),
    )
    print(answer.answer)
```

Chunking belongs to the collection: declare it once with
`client.create_collection(..., chunking={"max_tokens_in_chunk": 128, "number_of_overlap_tokens": 0})`
and leave both keys out of the indexing calls; `client.embedders_info()` reports the
`max_model_length` of each embedder, which is the ceiling of a chunk. Passing the values per call
(or once per client with `default_indexing_options`) still works, and a split which cannot exist
(`overlap >= chunk`) raises `SSEValueError` before the request goes out.
`percentage_rank_mass` of `generate_answer` stays required.

- **Coverage**: collections (including their search / RAG profile with `set_collection_options`), file and raw-text
  indexing, hybrid search, RAG answers and their ratings, knowledge-quality votes (`rate_knowledge`), the
  `document_content` preview, embedder/reranker/generative model listings, chats (with `delete_chat`), and
  authentication (static token, username/password login, Keycloak code exchange).
- **API quirks encoded once**: `options`/`query_options`/`indexing_options` sent as JSON strings where the views call
  `json.loads()`, `files[]`/`texts[]` form fields, endpoint paths without a trailing slash, and the
  `{"status": false, "errors": [...]}` envelope translated into typed exceptions (`SSEAPIError`,
  `SSEAuthenticationError`, ...).
- **Configuration** through the constructor or `SSE_API_HOST`, `SSE_API_TOKEN`, `SSE_API_PREFIX`, `SSE_API_LANGUAGE`,
  `SSE_API_TIMEOUT`; versioned deployments need `api_prefix="api/v1"`.
- **Escape hatch**: `client.request("GET", "some_endpoint")` reaches any endpoint, and every returned object keeps the
  raw payload in `.raw`.

Full documentation lives in [sse_lib/README.md](sse_lib/README.md).

---  

## Management & Administrative Tools

### Django Management Commands

All standard Django commands are available (`runserver`, `migrate`, `createsuperuser`).  
Additional project‑specific commands are provided by the `sse_tools` scripts:

| Command                                   | Description                                                                                    |
|-------------------------------------------|------------------------------------------------------------------------------------------------|
| `python -m sse_api.manage runserver 0.0.0.0:8271` | Starts the development server (default port 8271 in `run-api.sh`).                             |
| `./run-rest-api-gunicorn.sh`                       | Starts the API on gunicorn on the same port (8271); used by `./run.sh start`.                   |
| `python -m sse_api.manage migrate`                | Applies database migrations (including the generated migration files under `chat/migrations`). |
| `python -m sse_api.manage createsuperuser`        | Creates a Django superuser for the admin UI (if `ENV_SHOW_ADMIN_WINDOW` is true).              |
| `python -m sse_api.manage reset_stale_indexing_jobs` | Closes indexing jobs and documents which were left running by a killed worker (`--minutes 60`, `--dry-run`). |
| `python -m sse_api.manage check_collection_chunking` | Reports the chunking of every collection; `--verify` measures the stored chunks with the tokenizer of the embedder, `--fix` repairs the declarations of the collections and `--dry-run` shows that plan (`--collection NAME`, `--limit`, `--json`). |

### Shell Scripts

- **`full-install.sh`** – End‑to‑end installer that sets up the virtual environment, installs required packages, creates
  the database, runs migrations, prepares the Milvus collection, adds a default organisation/user, and loads query
  templates.
- **`run-api.sh`** – Convenience wrapper that sets common environment variables (CUDA device, data upload limits, API
  keys) and starts the Django dev server.
- **`run-rest-api-gunicorn.sh`** – the same environment as `run-api.sh`, but starts the API on gunicorn
  (`gunicorn.conf.py`) on port 8271; this is what `./run.sh start` runs now. Accepts `--port`, `--bind` and
  `--workers`.
- **`index_to_milvus.sh`** & **`index_to_postgresql.sh`** – Quick wrappers around the Python indexing scripts for ad‑hoc
  runs.

All scripts are idempotent where possible; they log progress to stdout and rely on the underlying Python modules for
error handling.

---  

## Testing & Evaluation

The **evaluator** package (`src/sse_tools/evaluation/evaluator`) provides utilities for:

- **Loading test configurations** (JSON files defining test cases).
- **Running semantic search** with various parameters (max results, rerank, etc.).
- **Generating answers** using configured generative models.
- **Computing metrics of the answers** (BLEU, ROUGE) via `torchmetrics`.
- **Computing metrics of the ranking** (NDCG, MRR, Precision/Recall, AP/MAP) with `ir_metrics.py`, which needs
  neither PyTorch nor a running engine.

The main entry point is `tests_loader.py`, driven by `evaluate_embedder_search.py`. It writes results to Excel
(`.xlsx`) files for downstream analysis. Example usage:

```shell script
bash scripts/not_tested/evaluate_embedder_search.sh ./tests/config.json
# ... which is
python src/sse_tools/evaluation/evaluator/evaluate_embedder_search.py \
  -u alice \
  --test-configuration ./tests/config.json \
  -o results.xlsx
```

The output contains:

- **Aggregated statistics** per collection, test case, and model.
- **Human‑annotated answer comparisons** (precision/recall style).
- **The metrics of the ranking of every question** (`ndcg`, `mrr`, `precision`, `recall`, `average_precision`),
  measured on the documents of the search ordered by their mass against the files of the human answer.
- **Per‑chunk detailed results** for error analysis.

### The metrics of the ranking (`ir_metrics.py`)

A search is evaluated per question: a ranked list of documents and a set of relevant ones.

| Function | Answers |
|----------|---------|
| `dcg_at_k(scores, k)` | the gain of a ranking at a depth, discounted by `log2(position + 1)` |
| `ndcg_at_k(hits, truth, k)` | how close the top-K is to the perfect ranking of these documents (`[0, 1]`, comparable between questions) |
| `mrr_at_k(hits, truth, k)` | how early the first relevant document comes (`1 / position`) |
| `precision_recall_at_k(hits, truth, k)` | how much of the top-K is relevant, and how much of the relevant was found |
| `average_precision_at_k(hits, truth, k)` | the precision at every relevant hit, averaged over the relevant documents |
| `map_at_k(per_query, k)` | the mean of the above over a set of questions |

The ground truth of a test case is the files of a human answer. A name which differs from the name the indexer gave
to a document is resolved with the rule the evaluation already used (a Levenshtein distance below a tenth of the
length), and a file which resolves to nothing stays in the ground truth: a metric which forgot a document the search
missed would report a better recall than the reader deserves.

### Tuning the hyperparameters (`tune_search_parameters.py`)

Which ratio of the vector leg to the full-text leg is best for a legal collection is a fact about that collection,
not about the engine. The tuner measures it: it runs a golden dataset through the grid of the fusion weights, the
constant of the RRF and the rerank switch, scores every run with the metrics above, and reports the combinations
ordered by NDCG@k.

```shell script
python src/sse_tools/evaluation/evaluator/tune_search_parameters.py \
    --username default_user \
    --collection "MojaKolekcja" \
    --golden-dataset golden_dataset.json \
    --output-tuning-results tuning_results.xlsx \
    --k 10
```

The golden dataset is a JSON list of questions

```json
[
  {"question": "Jak dluga jest gwarancja?", "documents": ["regulamin.pdf"]}
]
```

or an object mapping a question to its relevant documents; `documents`, `relevant_documents` and `files` are all
accepted. `--grid grid.json` replaces the default grid (`dense_weight`, `lexical_weight`, `rrf_k`,
`rerank_results`).

Only the **ratio** of the fusion weights decides a fusion, so a combination which repeats a ratio already measured
(`0.6 / 0.4` and `0.3 / 0.2` are one search) is skipped: the default grid of 200 cells is measured in 160 runs.

The report is written as JSON (always) and XLSX (when the output path asks for it), and the winner is printed as a
search profile ready to be stored on a collection:

```shell script
POST /api/v1/set_collection_options
{"collection_name": "MojaKolekcja",
 "search_options": {"dense_weight": 0.7, "lexical_weight": 0.3, "rrf_k": 40, "rerank_results": true}}
```

---  

## Extending the Engine

The codebase is deliberately **plug‑and‑play**:

1. **Add a new embedding model** – Append an entry to `configs/embedders.json` and place the model files where
   `model_path` points. No code changes required.
2. **Add a new reranker** – Same procedure with `configs/rerankers.json`.
3. **Create a custom query template** – Edit `configs/query-templates.json` (or add a new file and load it via
   `QueryTemplatesLoaderController`). Define `data_filter_expressions` using Python syntax; the engine evaluates them
   safely with `eval`.
4. **Expose a new API endpoint** – Create a view inheriting from `APIView`, add the route to the appropriate `urls.py`,
   and use existing decorators (`required_params_exists`, `get_organisation_user`).
5. **Swap the LLM backend** – Implement a new subclass of `GenerativeModelControllerApi.LocalModelAPI` with custom
   request payload/response handling, then reference the new model name in `configs/generative-models.json`.

All extensions respect the existing permission model (token‑based authentication) and will automatically appear in the
OpenAPI/Swagger UI if `django-rest-swagger` is enabled.

---  

## Contribution Guidelines

1. **Fork the repository** and create a feature branch (`git checkout -b feature/your‑idea`).
2. **Write tests** for any new functionality (use the existing `src/sse_tools/evaluation/evaluator` test harness as a reference).
3. **Run the full test suite**: `pytest` (install via `pip install pytest`).
4. **Format code** with `black` and lint with `flake8`.
5. **Update documentation** – add a new section to this README, or improve docstrings.
6. **Submit a Pull Request** targeting the `main` branch. Ensure CI passes (if configured).

---  

## License

This project is licensed under the **Apache 2.0 License** – see the `LICENSE` file for full details.

---  

*Happy coding! 🚀*  
