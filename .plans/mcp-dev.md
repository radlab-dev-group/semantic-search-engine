# MCP server for the Semantic Search Engine — implementation plan

Target directory: `mcp/`. It is already announced in `DEPENDENCIES.md:215`
("Model Context Protocol server implementations (FastMCP servers and Ollama client)")
but the directory does not exist yet, so this plan creates it.

---

## 1. Goal and scope

Expose the search engine to MCP clients (Claude Desktop, Cursor, a custom agent)
as a set of tools: discover collections, run a hybrid search, read a whole
document, ask a RAG question, inspect the search history.

**In scope for v1** — read-only: `collections`, `documents`, `document_content`,
`categories`, `filter_options`, `question_templates`, `search_with_options`,
`rewrite_query`, `generative_answer`, model listings, `search_history`.

**Out of scope for v1** — chat (`new_chat` / `add_user_message`), indexing and
uploads, collection administration, deletion. They land in M6 behind a write flag.

**Non-goals**: the MCP server is not a second search implementation and not a
cache. It is a protocol adapter in front of `sse_lib`.

**Decisions taken** — read these first, they fix the order of work:

- **D1 — simple login first.** v1 ships **Option A** of section 17.4: every user
  authenticates with their own **static SSE token** (`Authorization: Token …`)
  taken from `POST api/login`, carried in the client configuration or in an
  environment variable reference. No IdP, no introspection, no JIT onboarding —
  a user is simply an account an admin created (section 5). SSO identity
  (Entra / Keycloak, Option B) is **M8**, not M0, and every milestone before it
  runs against a single-token backend.
- **D2 — read-only by default.** Every v1 tool carries `readOnlyHint` and the
  write tools of M6 stay off unless `SSE_MCP_ENABLE_WRITES=1`. This is a real
  control, not decoration: Copilot's cloud agent runs tools from a repository
  configuration **without asking for approval** (17.5), and code review only
  calls tools annotated read-only.
- **D3 — separate process over HTTP**, not a Django view (section 15).

---

## 2. Architecture

```
MCP client  ──JSON-RPC──>  mcp/ server  ──HTTP (sse_lib)──>  sse_api (Django/DRF)
stdio or streamable HTTP     own process, own venv              |
                                                               +--> Milvus (vectors)
                                                                 +--> PostgreSQL (FTS, history)
                                                                 +--> sse_models (embed / rerank)
```

Hard rules:

- The server **never imports** `django`, `pymilvus`, `torch` or anything under
  `sse_api.*`. It talks HTTP through `sse_lib` and nothing else. This is what
  keeps it startable in a second and runnable on a laptop against a remote API.
  (`sse_lib` has `requests` as its only runtime dependency.)
- **One `SSEClient` per process**, built once at startup from env, reused by
  every tool. Close it on shutdown.
- Every tool body is three steps: *args → `sse_lib` call → projection → content
  blocks*. No business logic, no retry loops of its own.
- The server adds **no** endpoint of its own to the API. Everything it does a
  human could do in the UI, so results stay auditable in `search_history`.

Why a separate process instead of a Django view: `sse_lib` already models the
whole contract, the server keeps its own dependency set, and stdio works without
any deployment. The Django-view variant is kept as a fallback (section 15).

---

## 3. Repository layout

```
mcp/
  pyproject.toml              # name sse-mcp, packages sse_mcp*, console script sse-mcp
  requirements.txt            # mcp, sse_lib, requests
  README.md                   # setup, env, client config, tool reference
  src/sse_mcp/
    __init__.py               # __version__
    server.py                 # entry point: FastMCP instance, transport choice, run()
    config.py                 # MCPConfig dataclass from env + client factory
    client.py                 # the single SSEClient, health probe, readiness message
    projection.py             # server payload -> compact dicts, truncation, budget
    errors.py                 # SSEAPIError / envelope -> readable MCP error text
    tools/
      __init__.py             # registry: register_all(server, config, client)
      collections.py          # list_collections, list_documents, get_document_content, list_categories
      search.py               # search, rewrite_query
      generation.py           # generate_answer, list_generative_models
      metadata.py             # filter_options, question_templates, embedders, rerankers
      history.py              # list_search_history, get_search, delete_search
      writes.py               # upload/index/delete, registered only when enabled
  tests/
    conftest.py               # canned JSON bodies + fake transport
    test_import_boundary.py
    test_config.py
    test_projection.py
    test_errors.py
    test_tools_*.py
    test_e2e.py               # marked, skipped without SSE_E2E_HOST
```

Entry points: `python -m sse_mcp.server` (stdio by default, `--transport http`
for streamable HTTP) and the console script `sse-mcp`.

---

## 4. Prerequisites

- A running SSE API: dev `./run.sh start` → `http://localhost:8271/api/`,
  or compose + nginx → `https://<host>/api/`.
- At least one collection with indexed documents (otherwise every search is empty).
- An account in the organisation that owns/sees those collections.
- Python >= 3.10 for the MCP process (the API host can stay on 3.12).

---

## 5. Phase 0 — the account and the token

This decides what the MCP server can see. Everything the tools return is filtered
by the organisation user behind the token: collections belong to an organisation,
and sharing is per collection (`private` / `users` / `organisation`, permission
`read` / `write`).

### 5.1 Create the organisation, group and user

Source of truth: `configs/user-group-organisation.json`, read by
`UserConfigReader` (`src/sse_api/system/controllers.py:12`). Schema:

```json
{
  "organisation": {"name": "RadLab", "description": "RadLab organisation"},
  "group":        {"name": "all",    "description": "All users group"},
  "users": [
    {"name": "mcp_service", "email": "mcp@example.com", "password": "CHANGE_ME"}
  ]
}
```

**Two traps.** (1) `configs/user-group-organisation.example.json` still carries
the legacy *flat* shape (`organisation_name`, `user_name`, `user_pass`) which
`UserConfigReader` does not read — copy the live `configs/user-group-organisation.json`,
not the `.example`. (2) `SETUP.md:161` documents `default_admin` / org `sse_default`
while the live file has `default_user` / org `RadLab`; trust the file.

Four ways to run it, all ending in the same controller:

```bash
bash scripts/admin/add_user.sh                            # defaults to configs/user-group-organisation.json
bash scripts/admin/add_user.sh configs/mcp-user.json     # a dedicated file for the MCP account
src/sse_api/initialize.sh add_user                        # same script, run from src/sse_api
./run.sh init                                             # migrate + semantic + add_user + templates
```

Under the hood: `python src/sse_tools/admin/add_org_group_user.py -u <config>` →
`SystemController.add_organisation` / `add_organisation_group` /
`add_organisation_user` (idempotent `get_or_create`, password through
`make_password`). Bulk variant for many accounts:
`src/sse_tools/admin/add_org_user_from_csv.py` (tab-separated CSV, pandas).

Inside compose:

```bash
docker compose --profile tools run --rm tools \
  python src/sse_tools/admin/add_org_group_user.py -u /app/configs/mcp-user.json
```

Recommendation: a **dedicated** `mcp_service` user in the same organisation as
the collections, so `POST api/login` works with plain DRF token auth even when
the deployment has `ENV_USE_KC_AUTH=1`.

### 5.2 Make the collections visible to that user

`add_organisation_user` creates the account but shares **no** collection with it.
A collection is visible when the user owns it, or its sharing scope is
`organisation`, or the user is in `shared_users`. Pick one:

- `sse_lib.SSEClient.set_collection_sharing(collection, scope="organisation", permission="read")`
  (or `POST api/set_collection_sharing`) — simplest for a shared knowledge base;
- list the MCP user explicitly in `shared_users` — tighter, per collection;
- create the collection **as** the MCP user, or transfer ownership.

Verify as that user: `GET api/collections` and read `is_owner`, `can_edit`,
`sharing.scope`, `document_count`.

### 5.3 Issue the token

`OrganisationLogin` (`src/sse_api/system/api.py:56`) subclasses DRF
`ObtainAuthToken` and answers with a **persistent** `Token` row
(`Token.objects.get_or_create`) — it does not expire:

```bash
curl -sS -X POST http://localhost:8271/api/login \
  -H 'Content-Type: application/json' -H 'lang: en' \
  -d '{"username":"mcp_service","password":"CHANGE_ME"}'
# -> {"token":"9f8a7b6c..."}
```

Put it in `.env` as `SSE_API_TOKEN` (never in the repo; `.env` is already
gitignored). Alternatives: `SSEClient(host, username=..., password=...)` logs in
lazily on the first call; or skip the login entirely and pass the token directly.

**Keycloak deployments** (`ENV_USE_KC_AUTH=1`): `POST login` with username and
password is not the path — the flow is `login_url` → browser redirect →
`login_with_code` → `refresh_access_token` (and the refresh token rotates). A
headless MCP server should not run that flow, so keep a DRF-token service account
for it even when the humans log in through Keycloak.

### 5.4 Prove it with curl before writing any code

```bash
TOKEN=$(curl -sS -X POST http://localhost:8271/api/login \
  -H 'Content-Type: application/json' -H 'lang: en' \
  -d '{"username":"mcp_service","password":"CHANGE_ME"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')

curl -sS http://localhost:8271/api/healthz

curl -sS -H "Authorization: Token $TOKEN" -H 'lang: en' \
  http://localhost:8271/api/collections

curl -sS -X POST http://localhost:8271/api/search_with_options \
  -H "Authorization: Token $TOKEN" -H 'lang: en' \
  --data-urlencode 'collection_name=<collection>' \
  --data-urlencode 'query_str=retention of logs' \
  --data-urlencode 'options={"max_results":5}'
```

Wire quirks the client already handles — do **not** re-implement them in the MCP
server, call `sse_lib`: `options` is a **JSON string** form field, endpoint paths
have **no trailing slash** (a trailing slash 404s), `lang` travels as a query
param, and the answer is wrapped in a `{status, ...}` envelope.

---

## 6. Configuration

Variables `sse_lib` already reads (`sse_lib/src/sse_lib/client.py:63`):

| Variable | Default | Meaning |
|---|---|---|
| `SSE_API_HOST` | – | `http://localhost:8271` (dev), `http://api:8000` (in compose), `https://<host>` (nginx) |
| `SSE_API_PREFIX` | `api` | `api/v1` once `main.api.major_version` is set in `configs/django-config.json` |
| `SSE_API_TOKEN` | – | the token from 5.3 |
| `SSE_API_LANGUAGE` | `pl` | the `lang` of every call |
| `SSE_API_TIMEOUT` | `60.0` | raise to 120–300 s; search + generation are slow |

MCP-specific (all read in `config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `SSE_MCP_TRANSPORT` | `stdio` | `stdio` or `http` |
| `SSE_MCP_HTTP_HOST` | `127.0.0.1` | bind of the HTTP transport |
| `SSE_MCP_HTTP_PORT` | `8272` | port (8271 API, 8280 models are taken) |
| `SSE_MCP_HTTP_PATH` | `/mcp` | mount path |
| `SSE_MCP_DEFAULT_COLLECTION` | – | used when a tool call omits the collection |
| `SSE_MCP_MAX_RESULTS` | `8` | default `max_results`, also the cap |
| `SSE_MCP_MAX_CHARS_PER_HIT` | `1200` | truncation of a chunk's text |
| `SSE_MCP_TOTAL_CHAR_BUDGET` | `12000` | whole-response cap; drop hits from the tail |
| `SSE_MCP_ENABLE_WRITES` | `0` | register the write tools |
| `SSE_MCP_ALLOW_COLLECTIONS` | – | comma-separated whitelist, empty = all visible |
| `SSE_MCP_INSTRUCTIONS` | – | server instructions string handed to the client |

`config.py` resolves them once, validates (host non-empty, prefix without a
trailing slash, ints/floats in range, port free) and fails with a single readable
message naming the offending variable. A missing token is an error **at startup**
when `SSE_MCP_TRANSPORT=http`, and a warning at startup for stdio (the first tool
call will fail with a clear 401 text instead).

---

## 7. Tool reference

Every tool returns text content plus a structured payload. Names below are the
`sse_lib` methods, which are the real contract.

### 7.1 Read tools

| Tool | `sse_lib` method | Endpoint |
|---|---|---|
| `list_collections` | `list_collections()` | `GET collections` |
| `list_documents` | `list_documents(collection)` | `GET documents` |
| `get_document_content` | `document_content(collection, document=..., text_id=..., from_page=..., max_pages=...)` | `GET document_content` |
| `list_categories` | `list_categories(collection)` | `GET categories` |
| `list_filter_options` | `list_filter_options()` | `GET filter_options` |
| `list_question_templates` | `list_question_templates()` | `GET question_templates` |
| `search` | `search(collection, query, options)` | `POST search_with_options` |
| `rewrite_query` | `rewrite_query(query, generative_model=...)` | `POST rewrite_query` |
| `generate_answer` | `generate_answer_with_citations(query_response_id, options)` | `POST generative_answer` |
| `list_generative_models` | `list_generative_models()` | `GET generative_models` |
| `list_embedders` / `list_rerankers` | `embedders_info()` / `rerankers_info()` | `GET embedders` / `GET rerankers` |
| `list_search_history` | `list_search_history()` | `GET search_history` |
| `get_search` | `get_search_history(query_response_id)` | `GET get_search_history` |
| `delete_search` | `delete_search_history(...)` | `GET/POST delete_search_history` |

### 7.1.1 Tool annotations

Set `annotations` on every tool. Clients read them, and Copilot's cloud agent and
code review act on them (17.5): code review calls **only** tools whose
`readOnlyHint` is `true`, and a repository-configured server is used without an
approval prompt.

| Tool kind | Annotations |
|---|---|
| reads (`list_*`, `search`, `get_*`) | `readOnlyHint: true`, `idempotentHint: true` |
| `generate_answer`, `rewrite_query` | `readOnlyHint: true`, `idempotentHint: false` |
| `delete_search` | `readOnlyHint: false`, `destructiveHint: true`, `idempotentHint: true` |
| M6 writes | `readOnlyHint: false`, `destructiveHint` per tool |

`openWorldHint: true` everywhere — the corpus lives outside the server.
`search` and `generate_answer` are read-only *with respect to the corpus* even
though each inserts a row into the search history; say exactly that in the tool
description so the model does not treat a search as a mutation.

### 7.2 `list_collections`

Input: none.

Output per collection: `name`, `display_name`, `description` (capped at 300
chars), `document_count`, `active_document_count`, `default_generative_model`,
`can_edit`, `sharing.scope`. This is how the model learns that anything exists;
the description of the tool should say so ("call this first when the user does
not name a collection").

### 7.3 `search` — the main tool

Input (only `query` required):

| Param | Type | Maps to |
|---|---|---|
| `query` | str | `query_str` |
| `collection` | str | `collection_name`, or `SSE_MCP_DEFAULT_COLLECTION` |
| `collections` | list[str] | `collection_names` + `multi_collection_mode` |
| `multi_collection_mode` | `per_collection`\|`global_limit` | same |
| `max_results` | int | `options.max_results`, capped by `SSE_MCP_MAX_RESULTS` |
| `categories` / `documents` | list[str] | scope filters |
| `keywords` + `keywords_match` | list[str], `and`\|`any` | `options.keywords` |
| `hybrid_search` | bool | `options.hybrid_search` |
| `lexical_only` | bool | answers from the FTS leg alone (no embedding) |
| `min_similarity` | float 0–1 | `options.min_similarity` |
| `rerank_results` | bool | `options.rerank_results` |

Output: `{query, query_response_id, collection, collection_display_name, total,
hits: [...], truncated}` where a hit is `text` (truncated), `score`,
`score_normalized`, `similarity`, `document_name`, `page_number`, `text_number`,
`text_id`, `document_id`, `char_start`, `char_end`, `collection_label`,
`has_context`.

`query_response_id` **must** be in the output and in the tool description ("keep
it to ask a RAG question about these results") — `generative_answer` takes that
id, not the query.

Note: the server merges the request options over the collection's
`default_search_options` (`Collection.apply_search_defaults`), so the tuning
knobs (`dense_weight`, `lexical_weight`, `rrf_k`, `metadata_filter_groups`,
`max_chunks_per_document`) stay server-side on purpose. Only the list above is
exposed; `SearchOptions.extra` remains the escape hatch for a deployment that
needs one more.

### 7.4 `get_document_content`

Input: `collection`, `document` (name) **or** `text_id`, `from_page`, `max_pages`.
Output: the text window, `page_number`, `truncated`, `next_page`, `highlight`
when `text_id` was given. Tell the model in the description to follow
`next_page` while `truncated` is set.

### 7.5 `generate_answer`

Input: `query_response_id` (required), `generative_model`, `percentage_rank_mass`,
`query_instruction`, `system_prompt`, `answer_language`, `translate_answer`.

The server **requires** `generative_model` and `percentage_rank_mass` in
`query_options` — a `GenerativeOptions` missing them is serialised without the
key and rejected. Fill `generative_model` from the collection's
`default_generative_model` when omitted, and default `percentage_rank_mass`
to a sane value (e.g. 40) with an env override.

Use `generative_answer_with_citations` (it sets
`system_prompt_with_enumerated_documents=True`) so the answer carries numbered
`citations` the model can quote. Output: `response_id`, `answer`,
`answer_translated`, `generation_time`, `citations`.

### 7.6 Write tools (M6, `SSE_MCP_ENABLE_WRITES=1`)

`upload_and_index_files`, `add_and_index_texts`, `indexing_status`,
`delete_documents`, `delete_texts`, `set_documents_use_in_search`,
`rate_knowledge`. Each description states plainly that it mutates the index.

---

## 8. Projection rules (token budget)

The raw body of `search_with_options` is `{"results": {query, stats,
detailed_results, structured_results}, "query_response_id": N, "template_prompts": [...]}`.
`detailed_results` carries `text_str` **plus** `left_context` and
`right_context` per hit, and `structured_results` duplicates most of it. Sending
that through MCP would burn 10–40k tokens on one call.

`projection.py` therefore:

- keeps only the fields listed in 7.3 (they map 1:1 onto
  `sse_lib.models.SearchHit`, `sse_lib/src/sse_lib/models.py:287`);
- drops `left_context` / `right_context` (the model can fetch the document);
- truncates `text` at `SSE_MCP_MAX_CHARS_PER_HIT` on a sentence boundary and
  sets `truncated` on the hit;
- enforces `SSE_MCP_TOTAL_CHAR_BUDGET` by dropping hits from the tail and
  reporting `dropped_hits`;
- renders a compact text block per hit (`[1] doc.pdf, p.12, score 0.83` + text)
  so a client that only shows text still gets something readable;
- never emits `raw` / `stats` unless `SSE_MCP_VERBOSE=1`.

Rule of thumb to hit during M2: one `search` call should cost **under ~4k
tokens** for 8 hits.

---

## 9. Error mapping

The API answers with an envelope (`status`, `error_name`, localized `pl`/`en`
messages) and `sse_lib` raises `SSEAPIError` / `SSEConfigError` / `SSEValueError`.
`errors.py` turns those into one readable sentence, returned as an `isError`
result — never a stack trace:

| Server condition | MCP text |
|---|---|
| `COLLECTION_ACCESS_DENIED` | "collection `X` is not visible to this account — call `list_collections`" |
| `COLLECTION_NOT_FOUND` | same idea, plus the name that was sent |
| `INVALID_PARAMS` + a validator message | the validator message verbatim |
| 401 / 403 | "authentication failed — check `SSE_API_TOKEN` (and `SSE_API_PREFIX`)" |
| `ConnectionError` / `Timeout` | "the API did not answer within Ns — check `/api/healthz` and the model service" |
| `GENERATION_FAILED` | "generation failed for `query_response_id` N — is the generative model available?" |
| empty `hits` | **not** an error: return `total: 0` plus a hint to retry with a broader query |

Log every failure server-side with endpoint, `error_name` and elapsed time.

---

## 10. Transports

**stdio** (default, M4). `python -m sse_mcp.server`. The client spawns the
process; nothing is published. Best for local development and single-user setups.
Logs go to **stderr only** — stdout is the JSON-RPC channel.

**Streamable HTTP** (M5). Bind `SSE_MCP_HTTP_HOST:PORT`, mount `SSE_MCP_HTTP_PATH`.
For a shared deployment reachable by remote agents. Adds the questions of
authentication on the MCP side itself (section 15) — until then keep it on
loopback behind nginx.

---

## 11. Deployment on the API server

### 11.1 Same host, inside compose

New service in `docker-compose.yml`:

```yaml
  mcp:
    image: sse-api:${SSE_IMAGE_TAG:-0.0.2}     # reuse the API image, different command
    restart: unless-stopped
    env_file: .env
    environment:
      SSE_API_HOST: http://api:8000            # service name on the compose network
      SSE_API_PREFIX: api
      SSE_MCP_TRANSPORT: http
      SSE_MCP_HTTP_HOST: 0.0.0.0
      SSE_MCP_HTTP_PORT: "8272"
    ports:
      - "127.0.0.1:${MCP_HOST_PORT:-8272}:8272"
    depends_on:
      api:
        condition: service_started
    security_opt:
      - no-new-privileges:true
```

`SSE_MCP_TRANSPORT=http` + a published loopback port is the cheapest path: the
`sse_lib` code path is identical to the stdio one, and the API image already has
`requests`. If the image turns out to be too fat, give `mcp/` its own
`Dockerfile` with `pip install -r mcp/requirements.txt && pip install ./sse_lib`.

### 11.2 nginx

`nginx/sse.conf` currently routes `/` and `/api/healthz` to `sse_api`, so `/mcp`
has to be added as its own `location` **before** the catch-all, in the 443 server
block (and mirrored in the port-80 block only if unauthenticated probing is
wanted):

```nginx
upstream sse_mcp { server mcp:8272; keepalive 4; }

location = /mcp {
    proxy_pass http://sse_mcp;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto https;
    proxy_set_header Connection "";
    proxy_buffering off;          # the session streams
    proxy_read_timeout 600s;      # a RAG generation can take minutes
    proxy_send_timeout 600s;
}
```

### 11.3 `run.sh`

Add a `mcp()` function next to `models()` (`run.sh:713`), a `mcp)` arm in the
`case "$CMD"` block (`run.sh:820`), a line in `help()`, and the process in
`sse_processes()` (`run.sh:249`) so `down` and `status` manage it like the API
and the worker. It should `source .env`, activate the venv, `pip install -e
./mcp -e ./sse_lib` on first run, then exec the server in the foreground.

### 11.4 Local dev against a remote API

```bash
cd mcp
python -m venv .venv && source .venv/bin/activate
pip install -e . -e ../sse_lib
SSE_API_HOST=http://<api-host>:8271 SSE_API_TOKEN=<token> python -m sse_mcp.server
```

### 11.5 Registering the client

Four surfaces matter. What each one accepts (verified against the current
documentation; the identity consequences are in 17.5):

| Surface | Configuration | Transport | Credential mechanism |
|---|---|---|---|
| Copilot in VS Code | `$COPILOT_HOME/mcp-config.json` (`~/.copilot/…`), or workspace-root `.mcp.json` | stdio, http, sse | `env`, `headers`, `oauthClientId`, or the editor's OAuth flow |
| Copilot CLI | `~/.copilot/mcp-config.json`, project `.mcp.json` / `.github/mcp.json` | stdio, http, sse | `--env`, `--header`, `${VAR}` references |
| Copilot cloud agent / code review | repository **Settings → Copilot → MCP servers** | stdio, http, sse | `headers` / `env` with `COPILOT_MCP_*` secrets — **no OAuth** |
| Claude Desktop / Cursor | `claude_desktop_config.json`, `.cursor/mcp.json` | stdio (and http where supported) | `env` |

All of them take `tools: ["*"]` or an explicit allowlist — use the explicit list
in production, since the cloud agent does not ask for approval per call.

#### Copilot in VS Code

```json
{
  "mcpServers": {
    "sse": {
      "type": "stdio",
      "command": "/opt/sse/mcp/.venv/bin/python",
      "args": ["-m", "sse_mcp.server"],
      "env": {
        "SSE_API_HOST": "https://sse.example.com",
        "SSE_API_PREFIX": "api",
        "SSE_API_TOKEN": "${SSE_API_TOKEN}",
        "SSE_MCP_DEFAULT_COLLECTION": "regulaminy"
      },
      "tools": ["list_collections", "search", "get_document_content"]
    }
  }
}
```

`${NAME}` and `${NAME:-default}` are expanded in stdio `command` / `args` / `env`
**and in HTTP header values**, which is how a token stays out of the file. For an
HTTP server the same entry becomes `{"type": "http", "url": "https://…/mcp",
"headers": {"Authorization": "Bearer ${SSE_API_TOKEN}"}}`. `oauthClientId` is a
**flat** field in the portable file (the editor-managed `.vscode/mcp.json` format
nests it as `oauth.clientId` and offers a *Set Client Secret* CodeLens) — that is
the hook Option B would use later, since VS Code then runs the OAuth flow itself.
Do not copy editor-only fields (`inputs`, `envFile`, `dev`, `sandboxEnabled`) into
a portable file, and note that the workspace-root guided form rejects `${…}`.

#### Copilot CLI

```bash
copilot mcp add --transport http sse https://sse.example.com/mcp \
  --header "Authorization: Bearer ${SSE_API_TOKEN}" \
  --tools "list_collections,search,get_document_content"
```

`--env KEY=VALUE` for stdio, `--header` for remote, `--timeout MS`, `--transport
stdio|http|sse`. Project-level configuration is `.mcp.json` (any directory up to
the repository root) or `.github/mcp.json` for shared, committed setup — and the
docs are explicit that **credentials must not be committed** there, only
referenced. In `copilot -p` prompt mode, project-level servers load only when the
directory is trusted, otherwise set
`GITHUB_COPILOT_PROMPT_MODE_WORKSPACE_MCP=true`.

#### Copilot cloud agent / code review (repository settings)

The configuration is pasted into repository settings, not a file, and secrets are
**repository Agents secrets or variables whose name starts with `COPILOT_MCP_`**:

```json
{
  "mcpServers": {
    "sse": {
      "type": "http",
      "url": "https://sse.example.com/mcp",
      "headers": { "Authorization": "Bearer ${COPILOT_MCP_SSE_TOKEN}" },
      "tools": ["list_collections", "search", "get_document_content"]
    }
  }
}
```

Substitution accepts `$VAR`, `${VAR}` and `${VAR:-default}`, and every `string`
field except `tools` and `type` supports it. Two hard limits shape the design:
**remote servers configured here (or in a custom agent profile) do not support
OAuth**, so this surface can only ever carry a static token; and only tools are
used, never resources or prompts. Organisation and enterprise administrators can
also declare MCP servers in custom-agent YAML frontmatter.

#### Claude Desktop / Cursor

Claude Desktop (`claude_desktop_config.json`) / Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "sse": {
      "command": "/mnt/data2/dev/develop/semantic-search-engine/mcp/.venv/bin/python",
      "args": ["-m", "sse_mcp.server"],
      "env": {
        "SSE_API_HOST": "http://localhost:8271",
        "SSE_API_PREFIX": "api",
        "SSE_API_TOKEN": "<token>",
        "SSE_API_LANGUAGE": "en",
        "SSE_API_TIMEOUT": "180",
        "SSE_MCP_DEFAULT_COLLECTION": "<collection>",
        "SSE_MCP_MAX_RESULTS": "8"
      }
    }
  }
}
```

The token lands in that file → `chmod 600` and never commit it. For the HTTP
transport the same block shrinks to a `url` entry pointing at
`https://<host>/mcp`.

#### Enterprise control

An organisation can restrict which servers clients may run at all, through an MCP
**allowlist** (recommended: the enterprise `managed-settings.json` file, which
users cannot override) or through a **private MCP registry** with
*Restrict MCP access to registry servers* set to *Registry only* — the weaker of
the two. Both apply to Copilot CLI as well, so our server URL or registry entry
has to be listed before an organisation can use it. Approved servers can also be
distributed through an enterprise plugin marketplace instead of a registry.

### 11.6 Manual exploration

```bash
npx @modelcontextprotocol/inspector python -m sse_mcp.server
```

Use it in M2/M4 to check the tool list, the schemas and the size of a real
response before any client is involved.

---

## 12. Testing

- **Import boundary** (`test_import_boundary.py`): import `sse_mcp.server`, then
  assert no `django`, `sse_api`, `pymilvus`, `torch` in `sys.modules`. Mirrors
  `src/sse_api/engine/tests/test_import_boundaries.py`. This is the test that
  keeps the server light for a year.
- **Projection** with canned bodies (a real `search_with_options` response
  captured once as a fixture): field set, truncation at the boundary, budget
  dropping, `truncated` flags, empty result.
- **Tools** with a fake transport injected via `SSEClient(..., transport=...)`:
  assert the endpoint, the form fields (`options` as a JSON string!) and the
  projection. `collection_names` hoisting and `multi_collection_mode` included.
- **Config**: defaults, prefix normalization, int/float parsing, missing token.
- **Errors**: every row of the table in section 9.
- **E2E** (`test_e2e.py`, `@pytest.mark.e2e`, skipped without `SSE_E2E_HOST`):
  login → `list_collections` → `search` → `get_document_content`, asserting a
  non-empty hit set against the live stack.
- Repo tooling: add `mcp` to `testpaths` in `pyproject.toml`, to `run_types`
  in `check-dev.sh` (`mypy src/sse_api sse_lib mcp`), and keep black's
  `line-length = 85`. `bandit` runs over `src/` — decide whether `mcp/src` joins.

---

## 13. Documentation

- `mcp/README.md` — install, env table, token setup, client config, tool
  reference, troubleshooting (401, empty results, timeouts).
- `README.md` + `README-pl.md` — a "MCP server" section and a TOC entry.
- `DEPENDENCIES.md:215` — the row exists already; make it accurate (FastMCP
  server + Ollama client) once the code is in.
- `CHANGELOG.md` entry + `.version` bump, following the existing style.
- `SETUP.md` — the "attach a user" steps from section 5, since that is the part
  a newcomer gets wrong.

---

## 14. Milestones

M0–M4a are the release on **Option A** (decision D1): static per-user tokens, no
IdP. M5 is the deployment, M6 the writes, M7 the docs, and **M8** (section 17.8)
is the SSO upgrade.

**M0 — account and token.** `mcp_service` user created, collections shared,
`curl` login returns a token, one successful `search_with_options` by hand.
*Acceptance: the curl in 5.4 returns hits.*

**M1 — scaffold.** `mcp/` package, config, one `SSEClient`, a `ping`/`health`
tool, stdio transport running. *Acceptance: the Inspector lists one tool and it
answers.*

**M2 — read tools + projection.** `list_collections`, `search`,
`list_documents`, `get_document_content`, plus `projection.py` and `errors.py`.
*Acceptance: a search through the Inspector costs under ~4k tokens and every
error row of section 9 has a readable message. Every tool carries the annotations
of 7.1.1.*

**M3 — generation.** `generate_answer`, `rewrite_query`, model listings,
`question_templates`, `filter_options`. *Acceptance: `search` → `generate_answer`
returns an answer with numbered citations.*

**M4 — stdio polish.** History tools, instructions string, logging to stderr,
write-tool flag plumbing, tests green. *Acceptance: works end to end in Claude
Desktop.*

**M4a — per-user tokens on Option A.** An `OrganisationUser` and a token per
developer, `whoami`, per-credential client cache, the four client configurations
of 11.5 documented, and a `COPILOT_MCP_SSE_TOKEN` repository secret for the cloud
agent. *Acceptance: two developers with different collection sharing see
different `list_collections` from their own Copilot — no backend change.*

**M5 — HTTP transport + deployment.** streamable HTTP, compose service, nginx
`location`, `run.sh mcp`. *Acceptance: a second machine reaches
`https://<host>/mcp` and searches.*

**M6 — write tools.** Upload/index/indexing-status/delete behind
`SSE_MCP_ENABLE_WRITES=1`. *Acceptance: a document is indexed through MCP and
findable afterwards.*

**M7 — docs and release.** READMEs, CHANGELOG, `.version`.

**M8 — SSO identity.** Section 17.8: `ENV_USE_INTROSPECT=1`, protected-resource
metadata, claim → user mapping, Entra or Keycloak onboarding.

---

## 15. Risks and decisions to watch

- **Prompt injection.** Indexed documents are untrusted text the model reads.
  With write tools enabled, a malicious document can talk the model into
  `delete_collection`. Hence read-only by default and an explicit flag.
- **One token = one visibility scope.** A service account sees what *that user*
  sees. Multi-user agents want a token per user (stdio: per-client config) or a
  deliberate "everyone sees the shared base" decision.
- **Long generations.** `generative_answer` can take minutes; nginx
  `proxy_read_timeout` and `GUNICORN_TIMEOUT=300` bound it. Keep
  `SSE_API_TIMEOUT` above the API's own limit or the client gives up first.
- **History growth.** Every MCP search writes a `UserQueryResponse`. An agent
  in a loop can flood `search_history`; consider a `record_history=False` option
  if one exists, otherwise a cleanup job.
- **Token blowup.** The single highest-risk item in practice; section 8 is the
  mitigation and M2 is where it gets verified.
- **Endpoint drift.** `sse_lib` documents that backend serializers do not
  guarantee a stable shape — keep `raw` in the projection layer and never index
  into a payload positionally.
- **Fallback if a separate process is rejected**: mount the MCP HTTP transport
  as a Django view. You reuse auth and serializers and skip the HTTP hop, but
  `mcp` enters the API image's `requirements.txt`, stdio stops working, and the
  server can no longer run beside the API. Prefer the separate process.

---

## 16. Open questions

1. Own image for `mcp/`, or reuse `sse-api` with a different command?
2. Expose `chat` as one `ask_in_chat` tool, or keep generation stateless?
3. One `search` + `generate_answer` pair, or a third `ask` tool that does both?
4. Does the HTTP transport need its own auth (bearer token on `/mcp`) in M5, or
   is loopback-behind-nginx enough until then?
5. `mcp/src` into `bandit` and `mypy` in `check-dev.sh` — yes or later?

---

## 17. Identity: per-user accounts, SSO (Entra / Keycloak) and Copilot

The question this section answers: can an organisation's users be recognised by
the login they already have (Entra, Keycloak, Copilot), provisioned as
`OrganisationUser`s, and see exactly the collections their account is allowed to
see — instead of one shared service token?

### 17.1 What the backend already does

`src/sse_api/config/settings.py:119` picks one of two stacks:

| Mode | Auth class | Token store | Token lifetime |
|---|---|---|---|
| No SSO (`ENV_USE_KC_AUTH=0`, …) | `rest_framework.authentication.TokenAuthentication` | DRF `authtoken.Token` | **permanent** key |
| KC / OAuth v1 / OAuth v2 | `sse_api.authorization.GATokenAuthentication` | custom `authorization.models.Token` (`acc_token`, `refresh_token`, `decoded_token`, `is_active`, FK `SessionState`) | the IdP's access token |

`ENV_USE_INTROSPECT=1` is a third switch on top of the SSO stack: a bearer token
is verified by **calling the IdP's introspection endpoint** instead of decoding a
JWT locally.

Login flows:

- `POST api/login` (`username`, `password`) → `OrganisationLogin`
  (`src/sse_api/system/api.py:56`) → a persistent DRF `Token.key`. Only meaningful
  in the non-SSO stack.
- `POST api/login_url` → state + authorization URL → browser → IdP → redirect
  with `code` + `state` → `POST api/login` (`code`, `state`) →
  `RdlAuthGrantAccTokenHandler.get_rdl_auth_user_for_token` (`…/core/handlers.py:183`)
  → verify/decode → user → `__add_token_for_user`.

Identity mapping (`…/core/handlers.py:22`): `DEFAULT_USER_ID` is **`email`** for
Keycloak and **`unique_name`** for OAuth v1/v2 (the OAuth v2 path is built on
`{host}/{provider}/oauth2/v2.0`, i.e. the Microsoft identity platform shape — so
Entra is already a supported shape, not a new one). `MAPPINGS_REQUIRED` also
demands `given_name` / `family_name` under Keycloak. `__is_user_role_ok` gates
admission by `accepted_user_roles` (`["*"]` = everyone), read from
`user_role_main_scope` / `user_role_scope_variable`.

### 17.2 JIT provisioning already exists — on one path

`src/sse_api/engine/core/middleware.py:43` installs a `middleware_callback`
whenever any SSO mode is on. It calls `SystemController.add_organisation` +
`add_organisation_group` + `add_organisation_user` with
`default_organisation` / `default_group` from `configs/auth-config.json`.

**The catch:** `AuthAuthenticationMiddleware.process_request`
(`src/sse_api/authorization/core/middleware.py:26`) invokes it only when
`introspect_log` is set, i.e. **only on the introspection path**:

```python
if introspect_log and middleware_callback is not None:
    middleware_callback(user=request.user)
```

Consequences worth knowing before designing anything:

- With `ENV_USE_INTROSPECT=1`, the **first request carrying an unknown bearer
  token** creates the Django `User` (`__introspection_get_or_add_user`), a `Token`
  row, and then the `OrganisationUser` in the default organisation and group.
  That is full just-in-time onboarding with no admin involved. DRF keeps the user
  the middleware assigned, so `@get_organisation_user` works from the first call.
- **Without** introspect, an SSO login creates a Django `User` and a `Token`, but
  **no `OrganisationUser`** → every endpoint decorated with
  `@get_organisation_user` answers `PermissionDenied("Organisation profile
  required.")` (`src/sse_api/system/core/decorators.py:24`). So the redirect
  flow alone is not enough for a multi-user MCP deployment.
- JIT users get `password=None` (created by `__get_or_add_user_from_user_info`
  before `add_organisation_user` runs, so its `get_or_create` sees
  `created=False` and never sets a password) — they cannot log in with a password.
- `__add_token_for_user` deactivates **all** previously active tokens of that
  user, so the SSO stack allows **one active session per user**: a web UI login
  kicks the MCP token, and vice versa. A hard constraint for Option B below.

### 17.3 What "visible" means

`RelationalDBController.get_visible_collections`
(`src/sse_api/engine/controllers/database/relational_db.py:68`) is a single `Q`
over four cases, all but the first requiring the same organisation:

1. `created_by=user` (ownership);
2. `visible_to_groups` ∩ the user's groups **in that organisation**;
3. `shared_with_organisation=True` and the creator in the same organisation;
4. `visible_to_users` contains the user.

Non-owner access is `read` unless `effective_shared_permission` says `write`.
So **groups are the access lever**: a JIT user lands in `default_group`, and
anything shared with that group is visible to every onboarded user.

### 17.4 Four ways to carry identity into the MCP server

**A — one static token per user (no SSO on the SSE side).** Each user runs their
own stdio MCP process with their own `SSE_API_TOKEN` in the client config. An
admin creates the account (`add_org_group_user.py` / `add_org_user_from_csv.py`)
and the user obtains the token with `POST api/login`. Works **today**, zero
backend changes. Costs: manual onboarding, a permanent non-expiring credential
in a JSON file, no central revocation. This is M0–M4 as planned.

**B — bearer passthrough over streamable HTTP (the "recognised by SSO login"
case).** The MCP client connects to `https://<host>/mcp` with
`Authorization: Bearer <IdP access token>` — the MCP HTTP transport's OAuth 2.1
flow (protected-resource metadata → the client discovers the authorization
server → PKCE → token). The MCP server does **not** authenticate the user itself;
it forwards the same bearer to the SSE API. With `ENV_USE_KC_AUTH=1` +
`ENV_USE_INTROSPECT=1` the backend introspects it, resolves the user and JITs the
organisation profile. One server, N users, no per-user configuration.
Costs: an introspection round-trip per request (or per token), the one-active-token
per-user rule from 17.2, and the MCP client must be able to send a bearer token.
**Decision D1: this is M8, not the first release** — and 17.5 shows that not
every surface can even carry a per-user token.

**C — the MCP server validates the token and mints its own SSE session.**
Validate the JWT locally against the IdP's JWKS, read the subject (`email` for
Keycloak, `unique_name`/`oid`/`upn` for Entra), then keep a per-user
`SSEClient` whose token came from a real login and is cached (in memory, or on
disk keyed by subject). No introspection per call and no dependence on the
one-active-token rule. Costs: the MCP server owns a token cache and a refresh
story — the most code of the four.

**D — service token + acting user.** Forward the IdP identity for audit but call
the API with one service token. Attractive, but the backend has no notion of
"acting on behalf of", so every search would run as the service account and
visibility would be that account's. **Only worth it once the backend grows an
impersonation/audit concept** — treat it as a backend feature, not an MCP one.

**A ships first (decision D1)**, B is the target for M8, and C is only a fallback
if B's session rule or the introspection latency hurts. D waits for a backend
feature. The reason A is not merely "simpler" but the only thing every client
surface supports is in 17.5.

### 17.5 What the Copilot surfaces actually carry

Verified against the current VS Code and GitHub documentation. The short answer:
**every surface can attach a static credential, and only VS Code Copilot can run
an OAuth flow** — so a per-user IdP token cannot be assumed to arrive, which is
exactly why D1 puts simple login first.

| Surface | Config location | Can send a header/env credential | OAuth flow | Per-user identity |
|---|---|---|---|---|
| Copilot in VS Code | `$COPILOT_HOME/mcp-config.json`, workspace `.mcp.json` | yes (`env`, `headers`, `${VAR}`) | yes — `oauthClientId` / editor-managed `oauth.clientId`, browser flow, secret in SecretStorage | yes, per user's own config |
| Copilot CLI | `~/.copilot/mcp-config.json`, `.mcp.json`, `.github/mcp.json` | yes (`--header`, `--env`, `${VAR}`) | not documented | yes, per user's own config |
| Copilot cloud agent / code review | repository Settings → Copilot → MCP servers | yes (`headers`, `env`, `COPILOT_MCP_*` secrets) | **no** | **no** — one config per repository, shared by everyone |
| Claude Desktop / Cursor | client config | yes (`env`) | where the client supports it | yes, per user |

Consequences for this plan:

- **Option A works on all four surfaces.** A token in `env` (stdio) or in a
  `headers` value (http) is understood everywhere, which is the deciding argument
  for D1.
- **Option B is reachable from VS Code Copilot only.** It needs the editor's OAuth
  support: our server publishes protected-resource metadata, VS Code opens the
  browser, and the token arrives as `Authorization: Bearer <IdP token>`. The CLI
  does not document MCP OAuth, and the cloud agent forbids it for repository and
  custom-agent servers.
- **The cloud agent is inherently a service account.** One repository
  configuration, one `COPILOT_MCP_*` secret, no per-user token — so for Copilot
  coding agent the identity is "the repository", and audit has to say so. This is
  Option D in disguise, and it is the honest answer for that surface unless the
  backend grows impersonation.
- **Annotations are load-bearing.** Copilot code review calls only tools with
  `annotations.readOnlyHint: true`, and a repository-configured server is used
  autonomously with **no approval prompt**. Hence D2 and 7.1.1: annotate reads,
  keep writes behind `SSE_MCP_ENABLE_WRITES`, and allowlist tools explicitly.
- **Cloud agent supports tools only** — no MCP resources, no prompts. Nothing to
  build there; just do not rely on them.
- **Enterprise gate.** An organisation may restrict clients to an allowlist
  (`managed-settings.json`) or to a private registry; our URL must be listed.

#### Entra and Keycloak (for M8)

- **Entra**: register an application that exposes an API (`api://sse…`) with a
  scope, then clients request a token for that resource. The repo's
  `use_oauth_v2_authentication` already builds `{host}/{provider}/oauth2/v2.0`;
  `DEFAULT_USER_ID = "unique_name"` may need to become `oid`, `upn` or
  `preferred_username` depending on the claims your tenant emits — verify against
  a real token before committing, since `MAPPINGS_REQUIRED` rejects the login
  outright when a mapped claim is missing.
- **Keycloak**: a client with the audience in `auth-config.json`,
  `accepted_user_roles: ["*"]` (or a real role list) to admit your users, and a
  `default_organisation` / `default_group` for onboarding.
- For **both**, the MCP server has to become an OAuth **resource**: protected
  resource metadata, authorization-server discovery, and a mapping from the IdP
  subject to an `OrganisationUser` (the JIT path of 17.2, which needs
  `ENV_USE_INTROSPECT=1` today).

### 17.6 Identity resolution in the server

New module `src/sse_mcp/identity.py`, resolved once per tool call:

| Priority | Source | Behaviour |
|---|---|---|
| 1 | bearer token on the MCP request (Option B) | forwarded verbatim to the API; one `SSEClient` per token, cached |
| 2 | `SSE_API_TOKEN` in env | the single service account of section 5 |
| 3 | `SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD` | lazy `client.login()`, token cached per user |

`SSEClient` holds its token, so the cache is keyed by credential, not global.
Add a `whoami` tool (username, organisation, groups, number of visible
collections) — it is the fastest debugging aid there is and lets the model tell
the user *why* a collection is missing. Log `username` + endpoint + elapsed time
on every call for audit.

### 17.7 Backend changes this implies

1. **Fire `middleware_callback` on the redirect-login path too**, not only on
   introspection (`src/sse_api/authorization/core/middleware.py:63`) — otherwise
   every SSO user needs a manual `OrganisationUser`. Small change, large effect.
2. **Claim → organisation mapping.** `default_organisation` is a single bucket
   from config. Deployments with several SSE organisations need a rule (an IdP
   group or role claim → `Organisation`), which is a genuine backend addition.
3. **`accepted_user_roles`** as the admission gate, so an arbitrary token from
   the realm cannot onboard anyone.
4. Optional: a per-user token policy that survives a second login (17.2), if
   Option B has to coexist with the web UI.

### 17.8 Milestone

**M8 — multi-user identity (SSO).** `identity.py` with the three sources,
`whoami`, per-credential client cache, audit logging; `ENV_USE_INTROSPECT=1` on a
staging API; the MCP server publishing protected-resource metadata so VS Code
Copilot can run the OAuth flow; one Entra/Keycloak user onboarded without any
admin action. *Acceptance: two users with different collection sharing see
different `list_collections` through the same MCP endpoint.*

Ship before it: **M4a — per-user tokens on Option A.** Each user has their own
`OrganisationUser` and their own token in their own client configuration, the
cloud agent gets a `COPILOT_MCP_SSE_TOKEN` repository secret, and the
`mcp_service` account of section 5 becomes one account among many rather than the
only one. *Acceptance: two developers with different collection sharing see
different `list_collections` from their own Copilot, no backend change.*

**M4a is the first release; M8 is the upgrade.**

### 17.9 Open questions added

6. ~~Option A as the shipped default, or straight to B?~~ **Answered: A first
   (D1)** — B is M8, because the cloud agent cannot carry OAuth at all.
7. Does `default_group` stay the onboarding bucket, or does the first release
   need claim → group mapping?
8. Introspection per request, or a short-lived token cache in the MCP server?
9. For the Copilot cloud agent, is a single repository service account acceptable,
   or does audit need a real acting user (which means the backend feature of D)?
10. Which tool allowlist ships in the example configurations — the read three, or
    every v1 tool?

