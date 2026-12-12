# sse-mcp

A corpus-read-only **Model Context Protocol** server for a **Semantic Search Engine**
(SSE) deployment (`src/sse_api/` in this repository). It lets any MCP client —
GitHub Copilot in VS Code, Copilot CLI, the Copilot cloud agent, Claude
Desktop, Cursor — search the indexed collections, read the documents behind a
hit and ask for a RAG answer.

The server is a thin, own-venv process: it talks to the backend exclusively
over HTTP through [`sse_lib`](../sse_lib/README.md), so it never imports
Django, `pymilvus` or `torch`, starts in about a second and runs from a laptop
against a remote API.

```
MCP client  ──JSON-RPC──>  mcp/ server  ──HTTP (sse_lib)──>  sse_api (Django)
stdio or streamable HTTP      own process, own venv              |
                                                                +--> Milvus
                                                                +--> PostgreSQL
```

**Read only with respect to the corpus.** There is no upload, indexing,
deletion or rating. `search` persists a search-history row and
`generate_answer` persists an answer, so those two tools truthfully carry
`readOnlyHint: false`, `idempotentHint: false` and `destructiveHint: false`.
The other tools are read-only (`rewrite_query` invokes an LLM but stores no
chat). Clients which auto-approve only read-only tools may ask before search
or generation; allow those tools deliberately.

## Tools

| Tool | Endpoint | What it answers |
|---|---|---|
| `whoami` | `collections`, `organisation_users`, `healthz` | which account this is, whether the API answers, what it can see |
| `list_collections` | `GET collections` | the collections, their counts, default model and sharing |
| `list_documents` | `GET documents` | documents of a collection, with their `document_id` |
| `list_categories` | `GET categories` | categories a search can be scoped to |
| `get_document_content` | `GET document_content` | lossless document text windows continued with `next_cursor` |
| `search` | `POST search_with_options` | hybrid search; **persists history**, returns `query_response_id` |
| `rewrite_query` | `POST rewrite_query` | a follow-up plus bounded `{user, assistant}` turns made standalone |
| `generate_answer` | `POST generative_answer` | a RAG answer with citations; **persists the answer** |
| `list_generative_models` | `GET generative_models` | the models generation takes |
| `list_filter_options` | `GET filter_options` | the metadata a search can be filtered by |
| `list_question_templates` | `GET question_templates` | question templates of the organisation |
| `list_embedders` | `GET embedders` | embedders, `vector_size` and input limit |
| `list_rerankers` | `GET rerankers` | rerankers and their pair budget |
| `list_search_history` | `GET search_history` | searches this account ran before |
| `get_search` | `GET get_search_history` | one stored search with its hits and answers |

Every direct and indirect read enforces `SSE_MCP_ALLOW_COLLECTIONS`, including
`whoami`, stored searches (all collections of a multi-collection query),
answer generation, question templates and filter categories. A mixed selection
such as `collections: ["allowed", "denied"]` is rejected, never silently
narrowed. In shared-account HTTP mode `list_search_history`, `get_search` and
`generate_answer` are hidden by default to prevent cross-caller ID/history
access; use passthrough authentication for per-user RAG and history, or opt in
explicitly for one trusted group with `SSE_MCP_ALLOW_SHARED_HISTORY=true`.

## Installation

The server needs Python 3.10 or newer and its own environment:

```bash
cd mcp
uv venv .venv --python 3.12                            # or: python3.12 -m venv .venv
uv pip install -p .venv/bin/python ../sse_lib .        # or: .venv/bin/pip install ../sse_lib .
```

`pip install ./sse_lib ./mcp` from a checkout is the same thing. The package
requires `sse-lib>=0.1.5,<0.2.0` and `mcp>=2.3,<3.0`, plus its directly
imported `pydantic>=2.12` and `httpx2>=2.10` support (the latter is used by the
authenticated HTTP probe): `sse-lib` 0.1.3 lacks multi-collection constants and
models imported at startup. When publishing to
PyPI, **publish `sse-lib` 0.1.5 first and `sse-mcp` second**; installing both
from one checkout already resolves the sibling 0.1.5 package.

> **A venv on a CIFS or NFS mount.** Two things break when the checkout lives
> on a network share, and neither announces itself until something else fails.
>
> A share mounted with a forced `file_mode=0664` reports every file of the venv
> as mode 664, so the console scripts in `.venv/bin` (`sse-mcp`, `pytest`,
> `black`) cannot be executed and `uv pip install -p .venv/bin/python` fails
> with *permission denied*. The interpreter is spared: it is a symlink, and a
> symlink's own mode is never consulted.
>
> An SMB share mounted with `nounix` stores the target of an absolute symlink
> without its leading `/`, so `.venv/bin/python` silently becomes a *relative*
> link which only resolves while the client keeps the directory entry cached
> (`actimeo=1`) and then dies with *no such file or directory*. Link it
> relative and it survives — the count of `..` is the depth of `.venv/bin`
> below the root:
>
> ```bash
> ln -sfn ../../../../../../usr/bin/python3.12 .venv/bin/python
> ```
>
> Keep the venv on a local disk if you can. Otherwise install through an
> interpreter from one, and reach the module with `python -m sse_mcp` instead
> of the console script:
>
> ```bash
> uv pip install --python /usr/bin/python3.12 \
>   --target "$PWD/.venv/lib/python3.12/site-packages" ../sse_lib .
> PYTHONPATH=.venv/lib/python3.12/site-packages:src:../sse_lib/src \
>   /usr/bin/python3.12 -m sse_mcp --check
> ```

Verify the install without a client:

```bash
.venv/bin/sse-mcp --check           # logs in, probes /api/healthz, lists collections
.venv/bin/sse-mcp --version
```

## Credentials and authentication

There are **two different trust boundaries**: the MCP server authenticating to
SSE upstream, and an HTTP client authenticating to the MCP server. An
`Authorization` header sent to MCP is never implicitly treated as the server's
static `SSE_API_TOKEN`.

### Upstream SSE credentials

- **Username and password** (`SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD`): lazy
  login on the first call, then reuse of the token. Ordinary SSE password login
  uses a persistent DRF token; if it is ever rejected, the client clears its
  cached state and logs in again, at most once per request.
- **A static upstream token** (`SSE_API_TOKEN`): skips login. OAuth sessions
  created through `sse_lib.login_with_code()` refresh an expired/revoked access
  token once when a refresh token is available. A bare static token without a
  refresh token or password cannot renew itself and returns a clear 401/403.
- **Caller tokens** (`SSE_MCP_PASSTHROUGH_AUTH=true`): no shared upstream
  credential is configured; every MCP caller sends its own SSE token as the
  MCP Bearer token.

Missing shared credentials are fatal for shared-account HTTP and a warning for
stdio. `--check` needs a configured shared credential and therefore exits with
an explanation in passthrough mode.

### MCP client authentication over HTTP

Choose one model:

1. **Static MCP token, one trusted group.** Set a random
   `SSE_MCP_AUTH_TOKEN` (at least 32 characters, e.g. `openssl rand -hex 32`).
   The SDK validates `Authorization: Bearer <token>` in constant time. Upstream
   calls still use the configured service account. Stored-search tools are
   hidden unless `SSE_MCP_ALLOW_SHARED_HISTORY=true` explicitly declares that
   every holder of this token may share one history.
2. **Per-user passthrough (recommended for multiple users).** Set
   `SSE_MCP_PASSTHROUGH_AUTH=true`, leave `SSE_API_TOKEN`,
   `SSE_MCP_USERNAME` and `SSE_MCP_PASSWORD` empty, and configure each client
   with `Authorization: Bearer <that-user's-SSE-token>`. The server validates
   the token against SSE and routes calls through a bounded, idle-expiring
   per-token connection pool. Permissions, `query_response_id` values, history
   and generated answers stay with that user. Callers must supply a fresh
   token when theirs expires.
3. **Authenticating reverse proxy / private gateway.** Only when the proxy
   authenticates every request and network policy prevents bypassing it, set
   `SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP=true`. This is an explicit, logged
   opt-in; the MCP process itself then performs no client authentication and
   still uses one shared upstream account unless the deployment provides a
   separate per-user routing layer.

A bind other than `127.0.0.1`, `localhost` or `::1` **fails closed** unless one
of those modes is configured. SDK bearer auth on a non-loopback bind also
requires an **HTTPS** `SSE_MCP_PUBLIC_URL` (for example
`https://mcp.example.com/mcp`) for the protected-resource
metadata/`WWW-Authenticate` URL; plain HTTP is accepted only for a loopback
bind. Static Bearer mode is header authentication, not an interactive
OAuth login flow; put an OAuth-capable gateway in front if a client requires
browser-based discovery/authorization.

## Configuration

Everything is read from the environment once, at startup, and validated there —
a bad value fails with one sentence naming the variable. `.env.example`
carries the whole table with defaults; the ones worth knowing:

| Variable | Default | Meaning |
|---|---|---|
| `SSE_API_HOST` | – | **required**: `http://localhost:8271`, `http://api:8000`, `https://<host>` |
| `SSE_API_PREFIX` | `api` | the prefix the API is served under |
| `SSE_API_TOKEN` | – | static token; skips the login |
| `SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD` | – | the account the server logs in with |
| `SSE_API_LANGUAGE` | `pl` | `lang` of every call |
| `SSE_API_TIMEOUT` | `60` | seconds; raise it for generation |
| `SSE_MCP_IGNORE_QUESTION_LANG_DETECT` | `false` | `false` uses detected question language for PostgreSQL FTS stemming/stop words only (not hit filtering); `true` is a compatibility switch for pre-0.1.10 engines |
| `SSE_MCP_TRANSPORT` | `stdio` | `stdio`, `http` (alias of `streamable-http`) |
| `SSE_MCP_HTTP_HOST` / `_PORT` / `_PATH` | `127.0.0.1` / `8272` / `/mcp` | bind of the HTTP transport |
| `SSE_MCP_PUBLIC_URL` | local bind URL | external `https://…/mcp` resource URL; required for authenticated non-loopback HTTP |
| `SSE_MCP_AUTH_TOKEN` | – | static MCP client Bearer token, at least 32 chars (not the upstream `SSE_API_TOKEN`) |
| `SSE_MCP_PASSTHROUGH_AUTH` | `false` | validate each MCP Bearer token against SSE and call upstream as that caller |
| `SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP` | `false` | explicit opt-in only behind an authenticating, non-bypassable proxy |
| `SSE_MCP_ALLOW_SHARED_HISTORY` | `false` | expose stored-search/RAG tools on a shared HTTP account to one trusted caller group |
| `SSE_MCP_DEFAULT_COLLECTION` | – | collection used when a call omits it |
| `SSE_MCP_ALLOW_COLLECTIONS` | – | comma-separated whitelist, empty = all visible |
| `SSE_MCP_MAX_RESULTS` | `8` | default **and** cap of `max_results` |
| `SSE_MCP_MAX_CHARS_PER_HIT` | `1200` | truncation of one search hit's text |
| `SSE_MCP_MAX_DOCUMENT_CHARS` | `8000` | characters per document window before `next_cursor` continuation |
| `SSE_MCP_TOTAL_CHAR_BUDGET` | `12000` | hard cap of **each** MCP representation (`text` and valid `structuredContent` JSON) |
| `SSE_MCP_MAX_HISTORY_ENTRIES` | `20` | entries of `list_search_history` |
| `SSE_MCP_PERCENTAGE_RANK_MASS` | `40` | the option the backend requires for generation |
| `SSE_MCP_DEFAULT_GENERATIVE_MODEL` | – | model for `generate_answer` / `rewrite_query` |
| `SSE_MCP_VERBOSE` | `false` | add `stats` and `template_prompts` to a search |
| `SSE_MCP_LOG_LEVEL` | `INFO` | `DEBUG` … `ERROR`; the log goes to stderr |
| `SSE_MCP_INSTRUCTIONS` | – | replaces the server instructions |

When the total budget is tight, document windows are shortened **before**
`next_cursor` is encoded and optional metadata is shed first, so following the
cursor still reconstructs every source character. A budget too small to hold
even one character plus its opaque cursor returns a clear configuration error
instead of skipping text; keep at least `1000` when reading documents.

The command line overrides the environment for a single run: `--transport`,
`--host`, `--port`, `--path`, `--log-level`, `--check`, `--version`. Overrides
are merged **before** validation, so `--port 70000` or credential-free
`--transport http` is rejected exactly like the equivalent environment.

## Running

`run-server.sh` is the launcher. It reads the `.env` of the directory it is
**started from** — not of the one it lives in — picks an interpreter which can
import `sse_mcp`, and runs the server in the foreground:

```bash
cd /opt/sse/mcp             # any directory holding a .env
./run-server.sh             # the transport and the host come from .env
./run-server.sh --check     # log in, probe /api/healthz, list collections, exit
./run-server.sh --dry-run   # print the resolved command, start nothing
./run-server.sh --help      # every flag
```

Because the `.env` comes from the working directory, one copy of `mcp/` serves
any number of deployments — and the *Working directory* field of an MCP client
decides which `.env` a server that client spawns reads. Precedence: the flags
beat `.env`, and `.env` beats the variables passed in front of the command.

The script also refuses shared-account HTTP without upstream credentials
(passthrough excepted), checks for `sse-lib>=0.1.5` / MCP SDK 2.3 symbols, and
deduplicates candidate interpreters by `sys.prefix` — two venvs sharing one
base Python binary are still probed independently. It logs to **stderr** in
every mode, so stdout stays free for JSON-RPC.

The same thing without the script:

```bash
# stdio — what a client spawns
.venv/bin/python -m sse_mcp

# streamable HTTP with per-user SSE permissions and history
SSE_MCP_TRANSPORT=http SSE_MCP_HTTP_HOST=0.0.0.0 \
SSE_MCP_PASSTHROUGH_AUTH=true \
SSE_MCP_PUBLIC_URL=https://mcp.example.com/mcp \
  .venv/bin/python -m sse_mcp

# both documented module spellings start the same main()
.venv/bin/python -m sse_mcp.server --version

# with the MCP inspector
npx @modelcontextprotocol/inspector .venv/bin/python -m sse_mcp
```

Over stdio, **stdout is the JSON-RPC channel**: logs go to stderr and nothing
else may be printed. The module and the script both obey that; the uvicorn
access log of the HTTP transport does not, which is harmless there.

### Serving it from another machine

A host which is not the developer's laptop (say `192.168.100.67`) wants the HTTP
transport bound somewhere other than the loopback, plus a `.env` of its own:

```dotenv
SSE_API_HOST=http://192.168.100.67:8271
SSE_MCP_TRANSPORT=http
SSE_MCP_HTTP_HOST=0.0.0.0
SSE_MCP_HTTP_PORT=8272
SSE_MCP_USERNAME=mcp_service
SSE_MCP_PASSWORD=...
SSE_MCP_AUTH_TOKEN=replace-with-openssl-rand-hex-32-output
SSE_MCP_PUBLIC_URL=https://mcp.example.com/mcp
# Optional: only when all holders of the MCP token are one trusted principal.
SSE_MCP_ALLOW_SHARED_HISTORY=false
```

```bash
cd /opt/sse/mcp && ./run-server.sh --check    # once, against the live API
./run-server.sh                               # then leave it running
```

Ports in use around it: `8271` the API, `8280` the model service, `8272` this
server. Two things to keep in mind:

- The example uses SDK Bearer auth and one service account; clients send the
  `SSE_MCP_AUTH_TOKEN`, **not** the upstream password/token. For different end
  users, switch to `SSE_MCP_PASSTHROUGH_AUTH=true` and remove the service
  credentials so each caller uses its own SSE Bearer token.
- Terminate TLS at nginx (or another trusted proxy), forward the original
  `Authorization` header and prevent direct access to port `8272`. If the
  proxy itself provides authentication instead of MCP Bearer auth, the
  explicit `SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP=true` opt-in is required.
- Under a supervisor (`systemd`, `docker run --restart`) the server belongs in
  the foreground with `exec`, which is exactly what the script ends with.

### Checking a deployment: `scripts/probe.py`

`--check` says whether the API answers. `scripts/probe.py` says whether a
**search** answers, which is the other half — the embedder, the lexical leg
and the fusion can all be down while `healthz` is green:

```bash
# through the published server: initialize, tools/list, search
.venv/bin/python scripts/probe.py

# through sse_mcp itself, with no server in between
.venv/bin/python scripts/probe.py --in-process

# a question and a corpus of your own
.venv/bin/python scripts/probe.py \
    --query "zasady pisania zgodnie z tonem marki" \
    --collection ing_demo_ing_principles_amsterdam --max-results 5
```

It reads the same environment the server reads (`--mcp` overrides
`SSE_MCP_PUBLIC_URL` or the URL derived from `SSE_MCP_HTTP_*`). For an
authenticated endpoint it sends `SSE_MCP_PROBE_TOKEN`; otherwise it selects
`SSE_MCP_AUTH_TOKEN` in static mode or `SSE_API_TOKEN` in passthrough mode.
Keep tokens in the environment, not argv. It searches
`SSE_MCP_DEFAULT_COLLECTION` or every visible collection when no
`--collection` is given, and prints the steps and the hits. `--json` answers for a machine. The exit code is `0` when
every step answered, `1` when a step answered an error and `2` when the server
did not answer at all — the number of hits is reported, not judged: a corpus
which holds nothing about the query still proves both legs ran.

## Registering a client

Every surface takes an explicit `tools` list — use it, because a
repository-configured server is used without an approval prompt.

**VS Code / Copilot** (`~/.copilot/mcp-config.json`, or `.mcp.json` in the
workspace):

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
        "SSE_MCP_USERNAME": "mcp_service",
        "SSE_MCP_PASSWORD": "${SSE_MCP_PASSWORD}",
        "SSE_MCP_DEFAULT_COLLECTION": "regulaminy"
      },
      "tools": ["whoami", "list_collections", "list_documents", "search", "get_document_content"]
    }
  }
}
```

`${NAME}` and `${NAME:-default}` are expanded in `command`, `args` and `env`,
which is how a password stays out of the file.

**PyCharm / JetBrains AI Assistant** — *Settings | Tools | AI Assistant |
Model Context Protocol (MCP)* → **Add**. The dialog offers the same `mcpServers`
JSON as Claude, and either kind of connection:

*Streamable HTTP*, when the server runs on another machine or in a container:

```json
{
  "mcpServers": {
    "sse": {
      "url": "https://mcp.example.com/mcp",
      "headers": { "Authorization": "Bearer <SSE_MCP_AUTH_TOKEN or user SSE token>" }
    }
  }
}
```

*stdio*, when PyCharm spawns the server itself:

```json
{
  "mcpServers": {
    "sse": { "command": "/opt/sse/mcp/run-server.sh", "args": [] }
  }
}
```

and set **Working directory** to `/opt/sse/mcp`. That field is the whole point
of `run-server.sh`: the documented JSON schema of this dialog carries `command`,
`args` and `url` — no `env` block — so the variables have to arrive from a file,
and the working directory is what says which one. **Level** then makes the
server global or project-only.

Two details of this particular pairing:

- On a mount without exec bits (`file_mode=0664` on CIFS) the script cannot be
  started directly. Point `command` at `bash` and pass the script as its first
  argument: `{"command": "bash", "args": ["/opt/sse/mcp/run-server.sh"]}`.
- **Import from Claude** on the same dialog reuses a
  `claude_desktop_config.json` you already maintain.

After **Apply** PyCharm starts the server and the *Status* column says whether
it connected; the icon beside it lists the tools it exposes, and *Reconnect*
restarts it. The log of a spawned server lives under *Help | Show Log in
Explorer/Finder* → the `mcp` folder.

**Copilot CLI**:

```bash
copilot mcp add --transport http sse https://sse.example.com/mcp \
  --header "Authorization: Bearer ${SSE_MCP_AUTH_TOKEN}" \
  --tools "whoami,list_collections,search,get_document_content"
# In passthrough mode the header value is the individual user's SSE token.
```

**Copilot cloud agent / code review** — repository **Settings → Copilot → MCP
servers**, with a repository secret whose name starts with `COPILOT_MCP_`:

```json
{
  "mcpServers": {
    "sse": {
      "type": "http",
      "url": "https://sse.example.com/mcp",
      "headers": { "Authorization": "Bearer ${COPILOT_MCP_SSE_TOKEN}" },
      "tools": ["whoami", "list_collections", "search", "get_document_content"]
    }
  }
}
```

That surface carries a static token only (no OAuth) and uses tools, never
resources or prompts. Store the static `SSE_MCP_AUTH_TOKEN` value in
`COPILOT_MCP_SSE_TOKEN`. Because all cloud jobs share that principal, keep
`SSE_MCP_ALLOW_SHARED_HISTORY=false` and expose only the intended tools.

**Claude Desktop / Cursor** (`claude_desktop_config.json`, `.cursor/mcp.json`):
the stdio block above with `command` pointing at `.venv/bin/python`. The
credentials land in that file → `chmod 600`, never commit it.

## Token budget

The raw body of `search_with_options` carries `text_str` plus `left_context`
and `right_context` per hit and duplicates most of it in `structured_results`
— 10-40k tokens for one call. `sse_mcp/projection.py` keeps the fields a model
reasons with, cuts each hit at a sentence boundary, drops hits from the tail
over `SSE_MCP_TOTAL_CHAR_BUDGET` (reporting `dropped_hits`), and renders a
readable block per hit next to the structured payload:

```
3 hit(s) for 'remote work' in `regulaminy` (query_response_id=42)

[1] regulamin.pdf, p.12, score 0.83
Praca zdalna dozwolona jest …
```

One search of 8 hits should stay under ~4k tokens. Every projected hit retains
its technical `collection_name` as well as `collection_label`, so it can be
passed directly to `get_document_content`.

`SSE_MCP_TOTAL_CHAR_BUDGET` is a **hard budget for each representation**, not
only the hit list. Even a single 50,000-character first hit, filter metadata,
answers and history entries are fitted. `structuredContent` is always complete,
valid JSON (never a display string cut in the middle), optional fields/tail
items are dropped before workflow handles such as `query_response_id`, and the
human-readable block is re-rendered from the fitted payload. Counters such as
`returned`, `dropped_hits`, `returned_hits` and continuation offsets are
synchronized after fitting.

### Document continuation and stored-search pages

`get_document_content` bounds a window by both backend pages and
`SSE_MCP_MAX_DOCUMENT_CHARS`. It returns `next_cursor` whenever characters or
pages remain. Call the next window with **only** that cursor:

```json
{ "cursor": "<next_cursor from the previous answer>" }
```

The opaque, validated cursor carries the allowed collection, `document_id` (or
name), `chunk_type`, page and exact character offset. Continuation deliberately
omits the original `text_id`: the backend pins a `text_id` request to the hit's
page and `max_pages=1`, which used to loop forever. Consecutive `text` windows
contain no synthetic ellipses or skipped whitespace and reconstruct the source
character for character. Highlight offsets are exposed only when valid within
the returned excerpt. `previous_cursor` reads backwards in the current backend
window; a malformed cursor or a cursor for a now-disallowed collection is
rejected before any API request.

`list_search_history` filters disallowed entries **before** applying `offset`
and `limit`, and returns `next_offset`. `get_search` accepts `hit_offset` and
`hit_limit` and returns `next_hit_offset`; a tight character budget can shorten
that hit window further while keeping its next offset accurate.

`rewrite_query` accepts up to 12 chronological `historical_messages` entries of
exactly `{ "user": "...", "assistant": "..." }` (4,000 characters per message,
16,000 overall), so follow-ups such as “and its salary?” retain their context.

## Errors

A tool never returns a stack trace. `sse_lib` raises, `errors.py` turns it into
one sentence which says what to do next — `COLLECTION_ACCESS_DENIED` becomes
"call `list_collections`", a transport failure names the timeout and
`/api/healthz`, a bad credential names the variables. The SDK only passes a
message through when the tool raises `ToolError`, which is exactly what the
mapping does.

## Layout

```
mcp/
  pyproject.toml              # sse-mcp, console script, mypy/build metadata
  LICENSE                     # Apache-2.0 shipped in standalone wheels/sdists
  .env.example                # the whole configuration table
  run-server.sh               # launcher: the .env of the working directory
  src/sse_mcp/
    py.typed                  # PEP 561 marker shipped in the wheel
    config.py                 # MCPConfig from the environment, validated once
    auth.py                   # static and passthrough SDK TokenVerifiers
    client.py                 # shared connection or bounded per-token LRU pool
    budget.py                 # valid-JSON hard budget for structuredContent
    document_cursor.py        # validated lossless document continuations
    errors.py                 # exception -> one readable sentence
    projection.py             # models -> compact payload + matching text block
    server.py                 # MCPServer, auth/transport, logging, --check
    tools/
      __init__.py             # register_all() + the runner a body meets
      spec.py                 # ToolSpec and the MCP annotations
      scope.py                # which collection a call is aimed at
      collections.py          # list_collections, list_documents, categories, content
      search.py               # search, rewrite_query
      generation.py           # generate_answer, list_generative_models
      metadata.py             # filter options, templates, embedders, rerankers
      history.py              # list_search_history, get_search
      system.py               # whoami
  tests/                      # fake session, no API needed
```

## Development

```bash
cd mcp
.venv/bin/python -m pytest                        # unit + regression suite; live e2e skips without SSE_E2E_HOST
.venv/bin/python -m pytest -m e2e                 # against a live API
SSE_E2E_HOST=http://localhost:8271 SSE_MCP_USERNAME=u SSE_MCP_PASSWORD=p \
  .venv/bin/python -m pytest -m e2e
.venv/bin/python -m black --check src tests scripts
.venv/bin/python -m flake8 --max-line-length=100 src tests scripts
.venv/bin/python -m mypy src/sse_mcp
.venv/bin/python -m bandit -r src scripts -c ../.bandit -q
.venv/bin/python -m build                         # wheel + sdist, PEP 639 license metadata
bash -n run-server.sh
./run-server.sh --dry-run
```

The suite includes a real two-venv launcher regression (same base Python,
different `sys.prefix`), ASGI Bearer rejection, per-token passthrough routing,
allowlist bypasses, lossless document cursors, hard JSON budgets and both module
entry points. The module keeps its own environment and `testpaths`, while
`.github/workflows/mcp.yml` runs MCP + `sse_lib` tests on Python 3.10–3.13 and a
separate lint/type/security/wheel-install gate.

## Troubleshooting

| Symptom | Look at |
|---|---|
| MCP HTTP request answers `401` | client `Authorization: Bearer …`: `SSE_MCP_AUTH_TOKEN`, or the user's SSE token in passthrough; do not confuse it with a static upstream token |
| tool answers `Authentication failed (401/403)` | upstream `SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD` or `SSE_API_TOKEN`, OAuth token expiry/refresh, and `SSE_API_PREFIX` |
| startup requires `SSE_MCP_PUBLIC_URL` / refuses non-loopback HTTP | configure HTTPS public URL + Bearer/passthrough auth, or the explicit authenticating-proxy opt-in |
| `generate_answer` / history tools are absent over HTTP | shared-account mode hides them; use passthrough or deliberate `SSE_MCP_ALLOW_SHARED_HISTORY=true` |
| `Invalid document cursor` | pass the latest `next_cursor` unchanged and by itself; check the collection is still allowlisted |
| `SSE_MCP_TOTAL_CHAR_BUDGET is too small` | raise `SSE_MCP_TOTAL_CHAR_BUDGET` to at least `1000`; a continuation cursor cannot be truncated |
| `Login as … failed` | the account exists and belongs to the organisation of the collections |
| a collection is missing | `whoami`, then `list_collections`; `SSE_MCP_ALLOW_COLLECTIONS` may hide it |
| `No hit` | `hybrid_search=true`, a lower `min_similarity`, `lexical_only=true`, another collection |
| `did not answer within Ns` | `SSE_API_HOST`, `/api/healthz`, the model service; then `SSE_API_TIMEOUT` |
| `generation failed` | `list_generative_models`, and `SSE_MCP_DEFAULT_GENERATIVE_MODEL` |
| nothing in the client | the tool list: an explicit `tools` allowlist which does not name the tool |
| `./run-server.sh: permission denied` | a mount without exec bits — `bash run-server.sh` |
| `No interpreter which can import sse_mcp` | the venv of `mcp/`, or `--python /path/to/python`; `--dry-run` shows what was tried |
| the client connects, but no tools | the *Working directory* of the client entry — `run-server.sh` reads the `.env` from there |
