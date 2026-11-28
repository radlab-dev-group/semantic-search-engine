# Semantic Search Engine (SSE) — Setup & Run Instructions

> The `run.sh` script is the one-command launcher described here.
>
> In sync with the current code (service in `src/sse_api/`). The top-level `README.md` describes the **old**
> file layout — skip it.
> Most faithful source: `src/sse_api/README.md` + the code itself (`*/urls.py`, `configs/`, `initialize.sh`, `run-api.sh`).
> The engine no longer installs the model stack: inference lives in `src/sse_models` (see §5a and
> `src/sse_models/README.md`).

## ⚡ Quick start (TL;DR)

```bash
cd semantic-search-engine
./run.sh               # == all: venv + dependencies, PG + Milvus, initialization, start API
./run.sh cosine        # (one-off) existing collections → COSINE metric, no re-embedding
# API: http://localhost:8271/api/   (login: default_admin / password)
```

Step-by-step details below. Search computes **cosine similarity** (see §11).

## 0. What it is and where the code lives

- **Repo:** `semantic-search-engine/`
- **Service (backend API): `src/sse_api/`** — `python -m sse_api.manage`, `initialize.sh`, `run-api.sh`, `configs/`,
  `requirements.txt`.
- `src/sse_tools/admin/` + `scripts/admin/` — admin scripts (user, templates, Milvus, Postgres).
- Stack: **Python 3.11, Django + DRF**. Hybrid search = **Milvus** (vectors) + **PostgreSQL** (full-text) + RRF.
  Optionally an **LLM router** (RAG/chat).

## 1. Requirements

- **Python 3.11**, **Docker**.
- **PostgreSQL** — db `sse_backend`, user `admin`, password `SuperSecretPassword123`, host `localhost`,
  **port 5471**.
- **Milvus 2.3+** — host `localhost`, **port 19530** (+19121), db `sse_backend_engine`, `sse_user`/`sse_password`.
- **ML models** (paths from `configs/`) — embedders (`embedders.json`), reranker `radlab/polish-cross-encoder`
  (`rerankers.json`), denoiser `radlab/polish-denoiser-t5-base` and the extractive-QA model (`models.json`).
  Most of them live locally under **`/mnt/data2/llms/models/...`** and must exist **on the model host**
  (`sse_models`); the engine host needs none of them unless it runs the in-process fallbacks.  The `device` of
  every entry is a per-model torch device string (`cpu`, `cuda:0`, …) — the shipped
  `configs/embedders.json` / `configs/rerankers.json` point at `cpu` because the models are served by the
  service, which reads the same files; set the GPU there if you want the service to use it.
- **Optional** **LLM router** (RAG/chat only) — `LLM_ROUTER_API` + a model (`generative-models.json`).

> **Search-only works without the LLM router/DeepL/OpenAI.** RAG/chat require the router + generative models.

## 2. Virtual environment + dependencies

```bash
cd semantic-search-engine
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd src/sse_api
./initialize.sh dep     # pip install llm-router (radlab-data comes with requirements.txt)
```

Key packages of the **engine**: `django`, `djangorestframework`, `pymilvus>=3.0`, `psycopg2-binary`,
`radlab-data>=0.0.4`, `celery`, `gunicorn`, `openai`, `deepl`, `huggingface_hub`, `fasttext-langdetect`.
`requirements.txt` carries **no** `torch`, `transformers`, `sentence-transformers`, `sentencepiece` or
`spacy` — every inference operation (embedding, reranking, tokenization, truncation, denoising, extractive
QA, token chunking) is served over HTTP by `src/sse_models`, installed from `requirements-models.txt` on
the model host (§5a).  A single-host deployment which wants the in-process fallbacks installs both files:
`pip install -r requirements.txt -r requirements-models.txt` and keeps `SSE_MODEL_SERVICE_ENABLED=0`.

## 3. Start PostgreSQL

```bash
cd semantic-search-engine
bash scripts/admin/postgres.sh
```

Container `pg_sse_backend_engine`, `localhost:5471 → 5432`, user `admin`, db `sse_backend`, password
`SuperSecretPassword123` (1:1 with `configs/django-config.json`).
> Alternative: your own PG with the same parameters, or `ENV_DB_NAME/HOST/PORT/USERNAME/PASSWORD`.

The image is `postgres:latest` (`POSTGRES_IMAGE` in `.env`), and the data lives in the named volume
`postgres_data` mounted at `/var/lib/postgresql`.  Postgres >= 18 keeps its clusters under
`/var/lib/postgresql/<version>/docker and declares that directory as its volume, so mounting deeper, at
`.../data`, makes the image refuse to start.

The volume outlives `./run.sh down` and a container rebuild; re-running the script resumes the existing
container instead of creating an empty database.  Only `./run.sh clean` (containers + volumes) or
`docker volume rm postgres_data` deletes it.  A new PostgreSQL major version does not read the data
directory of the previous one — then either `pg_upgrade`, or start from scratch and re-index, because
PostgreSQL is the source of truth.

## 4. Start Milvus

```bash
# Milvus >= 3.0 requires the standalone deploy mode for an embedded etcd
docker run -d --name milvus-standalone \
  --security-opt seccomp:unconfined \
  -e DEPLOY_MODE=STANDALONE \
  -e ETCD_USE_EMBED=true \
  -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
  -e COMMON_STORAGETYPE=local \
  -v milvus_data:/var/lib/milvus \
  -p 19530:19530 -p 19121:19121 \
  milvusdb/milvus:v3.0.6 \
  milvus run standalone
```

Target: `localhost:19530`, db `sse_backend_engine`, `sse_user`/`sse_password` (`configs/milvus_config.json`).
> Overrides: `ENV_MILVUS_HOST/PORT/DBNAME/USER/PASSWORD`.

Upgrading from Milvus 2.x: the data of a 2.x collection is not carried over
by the 3.0 server, and the old collections do not have the `is_active`
field anyway.  PostgreSQL is the source of truth — drop the old volume
(`docker volume rm milvus_data`, or `./run.sh clean` for every volume at once)
and re-create and re-index the collections after the upgrade.

## 5. (Optional) LLM router — RAG/chat only

- Set `LLM_ROUTER_API` and, when authentication is enabled, `LLM_ROUTER_TOKEN` in `.env`.
- Model as defined in `configs/generative-models.json` (`google/gemma-4-12b-it` → `localhost:8080`).
- `OPENAI_API_KEY`/`DEEPL_AUTH_KEY` (placeholders in `run-api.sh`) — only when using those backends.

## 5a. (Optional, recommended) Model service — `src/sse_models`

Embedding, reranking, token counting, truncation, denoising, extractive QA and the token chunking of the
indexed pages can run on a separate host:

```bash
pip install -r requirements-models.txt      # torch + transformers + fastapi, no Django
./run.sh models                             # or ./run-models.sh, or python -m sse_models
# default: http://0.0.0.0:8280, role "all"
```

Point the engine at it in `.env`:

```bash
SSE_MODEL_SERVICE_ENABLED=1
SSE_MODEL_SERVICE_URL=http://<model-host>:8280
SSE_MODEL_SERVICE_TOKEN=
SSE_MODEL_SERVICE_FALLBACK_LOCAL=1   # degrade to in-process models when the service is down
```

Endpoints: `POST /v1/embed`, `/v1/rerank`, `/v1/tokenize`, `/v1/truncate`, `/v1/denoise`,
`/v1/extractive_qa`, `/v1/chunk`.  Roles (`SSE_MODELS_ROLE`): `all`, `embed`, `rerank`, `denoise`,
`extractive_qa`.  A failing service never fails a search: the engine opens a circuit breaker
(`SSE_MODEL_SERVICE_FAILURE_THRESHOLD` / `SSE_MODEL_SERVICE_COOLDOWN_SECONDS`) and falls back to the
in-process models, or to a plain answer.  When `SSE_MODEL_SERVICE_ENABLED=1` and token chunking is used,
the indexing host needs no model at all.  Details: `src/sse_models/README.md`.

## 6. Database initialization + account + templates

Everything runs from the repository root:

```bash
cd semantic-search-engine
./initialize.sh migrate               # python -m sse_api.manage migrate (PostgreSQL)
./initialize.sh semantic              # creates the DB in Milvus (sse_backend_engine)
./initialize.sh add_user              # org/group/user from user-group-organisation.json
./initialize.sh add_query_templates   # templates from query-templates.json
```

or everything at once: `./initialize.sh all`.

- **Default user** (`configs/user-group-organisation.json`): `default_admin` / `default_admin@email.me` /
  `password`; org `sse_default`.

## 7. Start the API server

```bash
cd semantic-search-engine
./run.sh start   # the API on gunicorn (src/sse_api/run-rest-api-gunicorn.sh), port 8271
./run-api.sh     # the same, but the Django dev server (manage.py runserver 0.0.0.0:8271)
```

**API: `http://localhost:8271/api/...`**

## 8. Verification (smoke test)

By default **DRF Token** auth (`ENV_USE_*_AUTH=0`):

```bash
curl -X POST http://localhost:8271/api/login \
  -H "Content-Type: application/json" \
  -d '{"username":"default_admin","password":"password"}'
# => {"token":"..."}   # then: Authorization: Token <token>
```

Flow (endpoints verified in `*/urls.py`; `MAIN_API_URL = "api"`, no version prefix):

```bash
# 1) Create a collection
curl -X POST http://localhost:8271/api/new_collection \
  -H "Authorization: Token $TOKEN" -H "Content-Type: application/json" \
  -d '{"collection_name":"my_docs","collection_display_name":"My Docs","collection_description":"test",
       "model_embedder":"radlab/polish-bi-encoder-mean","model_reranker":"radlab/polish-cross-encoder",
       "embedder_index_type":"HNSW"}'

# 2) Upload + index (multipart, files[])
curl -X POST http://localhost:8271/api/upload_and_index_files \
  -H "Authorization: Token $TOKEN" -F "files[]=@/path/doc.pdf" -F "collection_name=my_docs" \
  -F 'indexing_options={"prepare_proper_pages":true,"clear_text":true}'

# 3) Search (hybrid)
curl -X POST http://localhost:8271/api/search_with_options \
  -H "Authorization: Token $TOKEN" -H "Content-Type: application/json" \
  -d '{"collection_name":"my_docs","query_str":"data retention policy",
       "options":{"max_results":20,"rerank_results":true,"hybrid_search":true}}'
```

# 4) The same search in two collections (merged, capped by max_results)
curl -X POST http://localhost:8271/api/search_with_options \
  -H "Authorization: Token $TOKEN" -H "Content-Type: application/json" \
  -d '{"collection_names":["my_docs","other_docs"],"query_str":"data retention policy",
       "options":{"max_results":10,"multi_collection_mode":"global_limit"}}'

RAG/chat (requires the router): `POST /api/generative_answer`, `POST /api/new_chat`, `POST /api/add_user_message`.
The saved profile of a collection: `POST /api/set_collection_options` (`search_options`, `generation_options`).

> ⚠️ `src/sse_api/README.md` shows collection creation under `POST /api/collections/`, but in the code **creation** is
> `api/new_collection`, while `api/collections` is **listing** (GET). When calling the API, rely on `*/urls.py`.

## 9. What can be overridden (env / config)

- `django-config.json` (+ `ENV_DB_*`, `ENV_DEBUG`, `ENV_SECRET_KEY`, `ENV_ALLOWED_HOSTS`, `ENV_LOGGER`, `ENV_USE_AWS`,
  `ENV_USE_CELERY`).
- `milvus_config.json` (+ `ENV_MILVUS_*`).
- Models: `embedders.json`, `rerankers.json`, `models.json`, `generative-models.json` — after changing them,
  **restart the server**.
- Auth: `ENV_USE_KC_AUTH`/`ENV_USE_OAUTH_V1_AUTH`/`ENV_USE_OAUTH_V2_AUTH` (=1) + `configs/auth-config.json`
  (token auth by default).

## 10. Common "gotchas"

- Run the scripts **from the repository root**.
- The models under `/mnt/data2/llms/models/...` must exist **where they are loaded**: on the model host when
  `SSE_MODEL_SERVICE_ENABLED=1`, in the engine process only for the in-process fallback.  The denoiser and the
  QA model of `configs/models.json` run on the `device` declared there (check the GPU,
  `CUDA_VISIBLE_DEVICES=0`).
- Ports: **PG 5471**, **Milvus 19530/19121**, **API 8271** — avoid collisions.
- `prepare_semantic_db.py` reads `./configs/milvus_config.json` by default (which is why `initialize.sh semantic`
  invokes the tool as a module).
- **Collections created before COSINE was enabled** (before 2026-09-02) may have an `IP` index — their results will
  not be cosine; migrate them: §11.

## 11. Search — COSINE metric

The code **already computes cosine similarity by default** (commit `d9831f9`, 2026-09-02):

- new collections: `metric_type=COSINE` (`MilvusHandler.DEFAULT_COLLECTION_METRIC_TYPE`, `__add_milvus_collection`),
- indexes and queries: `INDEX_QUERY_PARAMS` (HNSW and IVF_FLAT) → `metric_type: COSINE`,
- the score from Milvus = cosine similarity; the `min_similarity` threshold (default **0.5**, range [-1, 1]) drops
  results weaker than the threshold,
- compatibility tests: `src/sse_api/engine/tests/test_similarity.py`.

**New collections** (created through the API `POST /api/new_collection`) automatically get COSINE — nothing to do.

**Existing collections** (`IP`/legacy index) — migrate them **without re-embedding** (the vectors are already in the
DB — the script releases the index and creates a new one with COSINE):

```bash
cd semantic-search-engine
./run.sh cosine                          # all collections (index IVF_FLAT by default)
./run.sh cosine --dry-run                # preview the operations (no changes)
./run.sh cosine --collection my_coll     # only the given collection (repeatable)
./run.sh cosine --index HNSW             # index type: HNSW | IVF_FLAT
```

Equivalent direct invocation (requires a running Milvus):

```bash
cd semantic-search-engine
python ../scripts/admin/milvus_index_to_cosine.py --all
python ../scripts/admin/milvus_index_to_cosine.py --collection my_coll --dry-run
```

Verification: `describe_index` for the collection must return `metric_type: COSINE` (e.g. via `pymilvus`).

> Note: `cosine` does not re-embed and does not touch the data — indexes only. Collections must exist; `--all`
> requires Milvus to be reachable (port 19530).

---
*Alternatively: `./run.sh all` performs steps 2–7 automatically (flags: `--no-venv/--no-infra/--no-init/--skip-server`);
`./run.sh cosine` — COSINE metric for existing data.*
