# Semantic Search Engine (SSE)

## Overview

The **Semantic Search Engine** (SSE) is a modular, Django‑based platform that combines **hybrid search** (vector + full-text), **generative AI**, and **content supervision** to provide powerful, context‑aware information retrieval.  
It supports:

- **Hybrid Search**: Combines Milvus vector search with PostgreSQL Full-Text Search using Reciprocal Rank Fusion (RRF).
- **Indexing**: High-performance batch indexing of documents into Milvus.
- **Filtering**: Rich metadata‑driven filtering and query‑template matching.
- RAG (Retrieval‑Augmented Generation) pipelines with locally‑hosted LLMs or OpenAI models.
- Multi‑user, organisation‑aware access control.
- Search across **one or several collections at once** (`collection_names`, merged with a global or a
  per-collection limit and annotated with the collection of every hit).
- Per-collection **search and RAG profiles** (`POST set_collection_options`), so a client does not repeat the
  same hyperparameters in every request.

## Architecture & Packages

| Package    | Purpose                                                                                                            | Key Modules                                                             |
|------------|--------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| **chat**   | Conversational interface on top of the search engine. Handles chat sessions, message state, and RAG orchestration. | `controllers.py`, `api.py`, `models.py`, `serializer.py`                |
| **data**   | Ingestion pipeline, relational DB models, utilities for preparing documents, and PostgreSQL Full-Text Search components. | `relational_db.py`, `semantic_db.py`, `query_templates.py`, `upload.py` |
| **engine** | Core search, embedding, reranking, and generative answer logic.                                                    | `search.py`, `models.py`, `embedders_rerankers.py`, `system.py`         |
| **system** | Organisation, group, and user management with token‑based authentication.                                          | `models.py`, `controllers.py`, `api.py`                                 |
| **config** | Global configuration, settings handling, and Django entry points.                                                | `settings.py`, `urls.py`, `wsgi.py`, `asgi.py`, `celery.py`             |
| **core**   | Shared utilities (errors, validation, constants, AWS handler).                                                  | `errors.py`, `validation.py`, `constants.py`, `aws_handler.py`         |

### Where the inference runs

The API and the engine core hold no model weights and import no
`torch`, `transformers` or `sentence-transformers` at module level: every
inference operation — embedding, reranking, token counting, truncation,
denoising, extractive QA — goes over HTTP to the model service
(`src/sse_models`, `SSE_MODEL_SERVICE_ENABLED` / `SSE_MODEL_SERVICE_URL`),
with the in-process models kept only as an explicit fallback of a
single-host deployment.  `src/sse_api/engine/tests/test_import_boundaries.py`
imports the engine in a process where those packages raise `ImportError`, so
the boundary cannot quietly regress.

File indexing reads the uploaded documents with the light core of
`radlab_data` (≥ 0.0.4, from PyPI), which imports without `torch` or `transformers`,
and *token* chunking (`max_tokens_in_chunk`) is a model-service operation
(`POST /v1/chunk`): the pages are cut with the tokenizer of the collection's
embedder, on the model host.  No engine host therefore needs the model
stack; only a single-host deployment without the service falls back to the
reader's own tokenizer, and that host installs the stack.

## Quick Start

1. **Clone the repository**
   ```bash
   git clone <repo_url>
   cd semantic-search-engine
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install --no-deps -e .
   ```

3. **Configure environment variables** (see *Configuration* below)
   ```bash
   export OPENAI_API_KEY=your_openai_key
   export DEEPL_AUTH_KEY=your_deepl_key
   export ENV_USE_KC_AUTH=0   # set to 1 to enable Keycloak auth
   ```

4. **Create runtime configuration**
   ```bash
   cp configs/django-config.example.json configs/django-config.json
   # ...fill in CHANGE_ME values, or run ./run.sh config
   ```

5. **Run migrations**
   ```bash
   python -m sse_api.manage migrate
   ```

6. **Start the server**
   ```bash
   python -m sse_api.manage runserver 0.0.0.0:8271
   ```

   The API will be available at `http://localhost:8271/api/...`.

## Configuration

All runtime settings are defined in `configs/django-config.json` (or overridden via environment variables).  
Key sections:

- **Database** – PostgreSQL connection details.
- **Milvus** – Vector store connection (`milvus_config.json`).
- **Models** – Embedders, rerankers, and generative models (`embedders.json`, `rerankers.json`,
  `generative-models.json`).
- **Authentication** – Enable Keycloak/OAuth via `ENV_USE_KC_AUTH`, `ENV_USE_OAUTH_V1_AUTH`, `ENV_USE_OAUTH_V2_AUTH`.
- **Logging** – Choose between `dev`, `demo`, `prod` loggers in `django-config.json`.

Refer to each app’s README (e.g., `chat/README.md`, `data/README.md`) for detailed settings.

## Typical Workflows

### 1. Create a Collection & Index Documents

``` bash
# Create a new collection (POST /api/new_collection)
curl -X POST http://localhost:8271/api/new_collection \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
        "collection_name": "my_docs",
        "collection_display_name": "My Documents",
        "collection_description": "Test collection",
        "model_embedder": "radlab/polish-bi-encoder-mean",
        "model_reranker": "radlab/polish-cross-encoder",
        "embedder_index_type": "HNSW",
        "chunking": {"max_tokens_in_chunk": 400, "number_of_overlap_tokens": 60}
      }'
```

`chunking` (with the optional `strict_chunking` flag) belongs to the collection: every later
indexing call may leave `max_tokens_in_chunk` / `number_of_overlap_tokens` out and is chunked the
same way. `GET filter_options` returns the defaults to prefill a form with, and `GET embedders`
returns `max_model_length` of every embedder — the largest chunk its model can take in.

Upload files (supports ZIP extraction, optional denoising, chunking):

``` bash
curl -X POST http://localhost:8271/api/upload_and_index_files \
  -H "Authorization: Token <your_token>" \
  -F "files[]=@/path/to/file.pdf" \
  -F "collection_name=my_docs" \
  -F "indexing_options={\"prepare_proper_pages\":true,\"merge_document_pages\":false,\
        \"clear_text\":true,\"use_text_denoiser\":false,\"check_text_lang\":true}"
```

### 2. Search with Options (Hybrid Search)

Hybrid search is enabled by default, merging Milvus vector results with PostgreSQL text search via **weighted**
RRF (`dense_weight` / `lexical_weight`, only their ratio matters).  Whatever the request does not name is filled
from the search profile of the collection.

``` bash
curl -X POST http://localhost:8271/api/search_with_options \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
        "collection_name": "my_docs",
        "query_str": "What is the policy on data retention?",
        "options": {
          "categories": ["Law"],
          "max_results": 20,
          "rerank_results": true,
          "hybrid_search": true,
          "dense_weight": 0.6,
          "lexical_weight": 0.4
        }
      }'
```

Several collections in one request — `collection_names` replaces `collection_name`, and
`options.multi_collection_mode` decides how the hits are merged (`global_limit` caps the total at
`max_results`, `per_collection` lets every collection return up to `max_results`):

``` bash
curl -X POST http://localhost:8271/api/search_with_options \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
        "collection_names": ["my_docs", "hr_docs"],
        "query_str": "How many days of leave do I have?",
        "options": {"max_results": 10, "multi_collection_mode": "global_limit"}
      }'
```

Each hit then carries `collection_name`, `collection_display_name` and `original_document_name`, and its
`document_name` is prefixed with the collection (`[HR docs] regulamin.pdf`).

Save the profile of a collection once instead of repeating the options:

``` bash
curl -X POST http://localhost:8271/api/set_collection_options \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "my_docs",
       "search_options": {"dense_weight": 0.7, "lexical_weight": 0.3, "rrf_k": 40},
       "generation_options": {"generative_model": "radlab/pLLama-3-8B-DPO-L", "temperature": 0.2}}'
```

### 3. Generate an Answer (RAG)

``` bash
curl -X POST http://localhost:8271/api/generative_answer \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
        "query_response_id": 123,
        "query_options": {
          "generative_model": "radlab/pLLama-3-8B-DPO-L",
          "percentage_rank_mass": 0.3,
          "answer_language": "pl",
          "translate_answer": false
        }
      }'
```

With `"system_prompt_with_enumerated_documents": true` in `query_options` every
fragment gets its own number `[n]` and the answer also carries a `citations` map
(`n`, `text_id`, `document_id`, `page_number`, `char_start`, `char_end`, text).

A follow-up question can be rewritten into a standalone retrieval query before
the search (`POST /api/rewrite_query/` with `query_str`, `generative_model` and
optional `historical_messages` of `{user, assistant}` turns); the chat does this
itself, `rewrite_query` is exposed for clients which search on their own.

### 4. Chat Interaction

Start a new chat session:

``` bash
curl -X POST http://localhost:8271/api/new_chat \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{"options": {}, "collection_names": ["my_docs", "hr_docs"], "multi_collection_mode": "global_limit"}'
```

Add a user message and receive an assistant reply:

``` bash
curl -X POST http://localhost:8271/api/add_user_message \
  -H "Authorization: Token <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
        "chat_id": 1,
        "user_message": "Explain the GDPR article 15.",
        "options": {"generative_model":"radlab/pLLama-3-8B-DPO-L"},
        "collection_name":"my_docs"
      }'
```

## Extending the Project

- **Add a new embedder or reranker**: Update `configs/embedders.json` or `configs/rerankers.json` and restart the
  server.
- **Custom query templates**: Edit `configs/query-templates.json` to define new grammar and data‑connector filters.
- **New generative backend**: Implement a wrapper similar to `OpenAIGenerativeController` or extend
  `GenerativeModelControllerApi`.
- **Authentication**: Switch to Keycloak or OAuth by setting the appropriate `ENV_USE_*` variables and providing the
  relevant config (`configs/auth-config.json`).

## License

This project is licensed under the Apache 2.0 License. See `LICENSE` for details.

--- 

*Happy searching!* 🚀

