### Overview

The **engine** package implements the core search‑and‑generation logic of the Semantic Search Engine.  
It glues together vector‑based semantic search (Milvus), embedding/reranking models, and generative language models.
It holds **no model weights and imports no `torch` / `transformers`** at module level: every inference operation goes
over HTTP to the model service (`src/sse_models`), and the in-process models are only an explicit fallback
(`src/sse_api/engine/core/models/backend.py`).  Supported since 0.1.9: weighted RRF, per-collection search / RAG
profiles, and a search spanning several collections (`core/multi_collection.py`).

### Package Structure

```
engine/
├─ controllers/
│   ├─ __init__.py
│   ├─ search/query.py             # SearchQueryController: new_query, new_query_in_collections, history
│   ├─ models_logic/               # Embedders/rerankers, denoiser, extractive QA, generative answers
│   ├─ embedders_rerankers.py      # Backward-compatibility shim over core/config/models_config.py
│   ├─ milvus.py                   # Milvus handler (connection, queries, etc.)

│   ├─ models.py                   # High‑level models for queries, responses & answers
│   ├─ question_answer.py.depr     # Deprecated QA helper (kept for reference)
│   ├─ search.py                   # Semantic search, indexing, filtering & result processing
│   └─ system.py                   # System‑level actions (e.g. rating answers)
├─ core/
│   ├─ __init__.py
│   ├─ middleware.py               # Authentication‑related middleware helpers
│   ├─ search_engine.py            # Protocol pipeline: retrieval, weighted RRF, stats, RAG context
│   ├─ multi_collection.py         # Merging / annotating hits of several collections (pure helpers)
│   ├─ query_pipeline.py           # The search pipeline as composable stages
│   ├─ diversity.py                # Per-document chunk caps (MMR-style diversification)
│   ├─ config/models_config.py     # Registries of the model catalogs
│   └─ models/backend.py           # RemoteBackend / LocalBackend: HTTP calls to sse_models (+ fallback)
├─ migrations/
│   └─ __init__.py
├─ __init__.py
├─ api.py                          # Public API endpoints (search, generative answer, rating, model listing)
├─ apps.py                         # Django AppConfig
├─ models.py                       # Django ORM models for queries, responses and answers
└─ urls.py                         # URL routing for engine‑specific endpoints
```

### Key Components

| Component                  | Purpose                                                                                                                                                                                                                                                                                                                                            |
|----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **models_config.py** (`core/config/`) | Reads `configs/embedders.json` and `configs/rerankers.json`, builds global registries (`ALL_AVAILABLE_EMBEDDERS_MODELS`, `ALL_AVAILABLE_RERANKERS_MODELS`) and provides helper methods (`get_embedder_path`, `get_reranker_path`, `get_embedder_vector_size`, `get_embedder_max_model_length`, `get_reranker_max_model_length`, `embedders_info`, `rerankers_info`). `max_model_length` is optional: an entry without it declares no input length limit. `controllers/models_logic/embedders_rerankers.py` is a backward-compatibility shim re-exporting this one registry. |
| **search.py**              | - `SearchQueryController` creates a `UserQuery`, runs the semantic search and stores the `UserQueryResponse`; `new_query_in_collections()` runs the same for a selection of collections and merges the hits. <br> - `DBSemanticSearchController` handles Milvus indexing/search, metadata filtering, reranking and result post‑processing. <br> - `DBTextSearchController` fetches raw text fragments from the relational DB for display.         |
| **models.py**              | Django ORM models: `UserQuery`, `UserQueryResponse`, `UserQueryResponseAnswer`. They store the query, its detailed results, and generated answers (including rating fields).                                                                                                                                                                       |
| **system.py**              | Service class (`EngineSystemController`) for system‑level actions such as persisting user ratings on generated answers.                                                                                                                                                                                                                            |
| **api.py**                 | REST API views: <br> • `SearchWithOptions` – run a search with complex options. <br> • `GenerativeAnswerForQuestion` – generate an answer from a stored query response. <br> • `ListGenerativeModels`, `ListEmbeddersModels`, `ListRerankersModels` – expose available model names and, for embedders and rerankers, `models_info` (vector size, device and `max_model_length`). <br> • `SetRateForQueryResponseAnswer` – record a user rating. |
| **middleware.py**          | Helper that registers a callback (when external auth is enabled) to auto‑create a default organisation hierarchy for newly authenticated Django users.                                                                                                                                                                                             |

### Typical Workflow

1. **Indexing** – Use `DBSemanticSearchController` (via the data layer) to push document text chunks into Milvus.
2. **Search** – Client POSTs to `/api/<version>/search_with_options` with `collection_name` (or `collection_names`
   plus `options.multi_collection_mode`), a query string and the search options. `SearchWithOptions` invokes
   `SearchQueryController.new_query()` (one collection) or `new_query_in_collections()` (several), which: <br>a) stores
   the `UserQuery` (the selection and the mode in `query_options`). <br>
   b) Calls `DBSemanticSearchController.search_with_options()` to retrieve ranked text fragments. <br>c) Persists a
   `UserQueryResponse`.
3. **Generative Answer** – Client POSTs to `/api/<version>/generative_answer/` with the `query_response_id` and
   generation options. The view uses `GenerativeModelController` to call model using `LLMRouterClient` object,
   optionally translating the answer. The generated answer is saved as a `UserQueryResponseAnswer`.
4. **Rating** – Users can rate the generated answer via `/api/<version>/rate_generative_answer/`;
   `EngineSystemController.set_rating()` updates the rating fields.

### Extending the Engine

- **Add a new embedder or reranker**: Extend the JSON config files under `configs/`, then re‑run the server – the
  registries will pick up the new entries automatically.
- **Custom post‑processing**: Subclass `DBSemanticSearchController` or add new helper methods in `search.py` and expose
  them via additional API endpoints.
