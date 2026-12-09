# sse-mcp

A read-only **Model Context Protocol** server for a **Semantic Search Engine**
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

**Read only.** There is no upload, no indexing, no deletion and no rating:
every tool is annotated `readOnlyHint: true`, which is what Copilot's code
review acts on. The write tools of the plan (`SSE_MCP_ENABLE_WRITES`) and the
evaluation layer come later.

## Tools

| Tool | Endpoint | What it answers |
|---|---|---|
| `whoami` | `collections`, `organisation_users`, `healthz` | which account this is, whether the API answers, what it can see |
| `list_collections` | `GET collections` | the collections, their counts, default model and sharing |
| `list_documents` | `GET documents` | documents of a collection, with their `document_id` |
| `list_categories` | `GET categories` | categories a search can be scoped to |
| `get_document_content` | `GET document_content` | text of one document, a window of pages |
| `search` | `POST search_with_options` | the hybrid search, with `query_response_id` |
| `rewrite_query` | `POST rewrite_query` | a follow-up question turned into a retrieval query |
| `generate_answer` | `POST generative_answer` | a RAG answer with numbered citations |
| `list_generative_models` | `GET generative_models` | the models generation takes |
| `list_filter_options` | `GET filter_options` | the metadata a search can be filtered by |
| `list_question_templates` | `GET question_templates` | question templates of the organisation |
| `list_embedders` | `GET embedders` | embedders, `vector_size` and input limit |
| `list_rerankers` | `GET rerankers` | rerankers and their pair budget |
| `list_search_history` | `GET search_history` | searches this account ran before |
| `get_search` | `GET get_search_history` | one stored search with its hits and answers |

`search` and `generate_answer` are read-only *with respect to the corpus* even
though each writes a row of the search history — the tool descriptions say so,
so a client does not treat a search as a mutation.

## Installation

The server needs Python 3.10 or newer and its own environment:

```bash
cd mcp
uv venv .venv --python 3.12                            # or: python3.12 -m venv .venv
uv pip install -p .venv/bin/python ../sse_lib .        # or: .venv/bin/pip install ../sse_lib .
```

`pip install ./sse_lib ./mcp` from a checkout is the same thing. `sse-lib` is
declared as `>=0.1.0` because PyPI still serves 0.1.3 while the server is
written against 0.1.5 of the sibling directory — install the checkout, not the
published release, until the version is out.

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

## Credentials

Two ways, in this order of preference:

- **A username and a password** (`SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD`). The
  server logs in on the first tool call and keeps the token for the life of the
  process, so a restart costs one `POST login`. This is the default of this
  build; the account needs to be a member of the organisation which owns the
  collections (see the identity section of `.plans/mcp-dev.md`).
- **A static token** (`SSE_API_TOKEN`), e.g. the key of `POST api/login` or a
  script which mints one. It skips the login entirely.

Missing credentials are fatal for the HTTP transport and a warning for stdio,
where the first tool call answers 401 instead.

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
| `SSE_MCP_IGNORE_QUESTION_LANG_DETECT` | `true` | a search sends no language of its own, so the engine does not scope both legs by the language the question is written in; `false` hands it back to the engine |
| `SSE_MCP_TRANSPORT` | `stdio` | `stdio`, `http` (alias of `streamable-http`) |
| `SSE_MCP_HTTP_HOST` / `_PORT` / `_PATH` | `127.0.0.1` / `8272` / `/mcp` | bind of the HTTP transport |
| `SSE_MCP_DEFAULT_COLLECTION` | – | collection used when a call omits it |
| `SSE_MCP_ALLOW_COLLECTIONS` | – | comma-separated whitelist, empty = all visible |
| `SSE_MCP_MAX_RESULTS` | `8` | default **and** cap of `max_results` |
| `SSE_MCP_MAX_CHARS_PER_HIT` | `1200` | truncation of one hit's text |
| `SSE_MCP_TOTAL_CHAR_BUDGET` | `12000` | cap of a whole answer; hits drop from the tail |
| `SSE_MCP_MAX_HISTORY_ENTRIES` | `20` | entries of `list_search_history` |
| `SSE_MCP_PERCENTAGE_RANK_MASS` | `40` | the option the backend requires for generation |
| `SSE_MCP_DEFAULT_GENERATIVE_MODEL` | – | model for `generate_answer` / `rewrite_query` |
| `SSE_MCP_VERBOSE` | `false` | add `stats` and `template_prompts` to a search |
| `SSE_MCP_LOG_LEVEL` | `INFO` | `DEBUG` … `ERROR`; the log goes to stderr |
| `SSE_MCP_INSTRUCTIONS` | – | replaces the server instructions |

The command line overrides the environment for a single run: `--transport`,
`--host`, `--port`, `--path`, `--log-level`, `--check`, `--version`.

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

The script also refuses to start over HTTP without credentials (naming the file
they were supposed to come from), and it logs to **stderr** in every mode, so
stdout stays free for JSON-RPC.

The same thing without the script:

```bash
# stdio — what a client spawns
.venv/bin/python -m sse_mcp

# streamable HTTP, for a shared deployment
SSE_MCP_TRANSPORT=http SSE_MCP_HTTP_HOST=0.0.0.0 .venv/bin/python -m sse_mcp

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
```

```bash
cd /opt/sse/mcp && ./run-server.sh --check    # once, against the live API
./run-server.sh                               # then leave it running
```

Ports in use around it: `8271` the API, `8280` the model service, `8272` this
server. Two things to keep in mind:

- The endpoint carries **no authentication of its own**. The SSE credentials
  belong to the server, not to its clients — anyone who can reach the port can
  search. Bind it to `127.0.0.1` and put it behind nginx, or firewall the port.
- Under a supervisor (`systemd`, `docker run --restart`) it belongs in the
  foreground with `exec`, which is exactly what the script ends with.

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

It reads the same environment the server reads (`--mcp` overrides the URL it
derives from `SSE_MCP_HTTP_*`), searches `SSE_MCP_DEFAULT_COLLECTION` or
every visible collection when no `--collection` is given, and prints the
steps and the hits. `--json` answers for a machine. The exit code is `0` when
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
    "sse": { "url": "http://192.168.100.67:8272/mcp" }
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
  --header "Authorization: Bearer ${SSE_API_TOKEN}" \
  --tools "whoami,list_collections,search,get_document_content"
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
resources or prompts.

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

One search of 8 hits should stay under ~4k tokens.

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
  pyproject.toml              # sse-mcp, console script sse-mcp
  .env.example                # the whole configuration table
  run-server.sh               # launcher: the .env of the working directory
  src/sse_mcp/
    config.py                 # MCPConfig from the environment, validated once
    client.py                 # the one SSEClient: lazy login, audited calls
    errors.py                 # exception -> one readable sentence
    projection.py             # models -> compact payload + text block
    server.py                 # MCPServer, transport, logging, --check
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
.venv/bin/python -m pytest                        # 115 tests, no network
.venv/bin/python -m pytest -m e2e                 # against a live API
SSE_E2E_HOST=http://localhost:8271 SSE_MCP_USERNAME=u SSE_MCP_PASSWORD=p \
  .venv/bin/python -m pytest -m e2e
.venv/bin/python -m black src tests
.venv/bin/python -m flake8 --max-line-length=100 src tests
bash -n run-server.sh                             # the launcher has no suite
./run-server.sh --dry-run                         # ... but it does have --dry-run
```

The module keeps its own gate on purpose: it has its own dependencies, so it is
not added to the repository-wide `testpaths` of `pyproject.toml` or to
`mypy` in `check-dev.sh` until its SDK is installed there too.

## Troubleshooting

| Symptom | Look at |
|---|---|
| `Authentication failed (401/403)` | `SSE_MCP_USERNAME` / `SSE_MCP_PASSWORD`, or `SSE_API_TOKEN`; and `SSE_API_PREFIX` |
| `Login as … failed` | the account exists and belongs to the organisation of the collections |
| a collection is missing | `whoami`, then `list_collections`; `SSE_MCP_ALLOW_COLLECTIONS` may hide it |
| `No hit` | `hybrid_search=true`, a lower `min_similarity`, `lexical_only=true`, another collection |
| `did not answer within Ns` | `SSE_API_HOST`, `/api/healthz`, the model service; then `SSE_API_TIMEOUT` |
| `generation failed` | `list_generative_models`, and `SSE_MCP_DEFAULT_GENERATIVE_MODEL` |
| nothing in the client | the tool list: an explicit `tools` allowlist which does not name the tool |
| `./run-server.sh: permission denied` | a mount without exec bits — `bash run-server.sh` |
| `No interpreter which can import sse_mcp` | the venv of `mcp/`, or `--python /path/to/python`; `--dry-run` shows what was tried |
| the client connects, but no tools | the *Working directory* of the client entry — `run-server.sh` reads the `.env` from there |
