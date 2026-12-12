"""
server.py
---------

Entry point, transport and logging.  Logs go to **stderr only**, because stdout
is the JSON-RPC channel over stdio.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Mapping, Sequence

from mcp.server.mcpserver import MCPServer

from . import __version__
from .auth import auth_settings, token_verifier
from .client import ConnectionLike, ConnectionProvider, SSEConnection
from .config import (
    LOG_LEVELS,
    MCPConfig,
    MCPConfigError,
    SERVER_NAME,
    STDIO,
    STREAMABLE_HTTP,
    load_config,
)
from .tools import register_all

logger = logging.getLogger("sse_mcp")

DEFAULT_INSTRUCTIONS = """\
Semantic Search Engine: hybrid search over indexed documents, and answers
generated from what the search finds.

Order of work:
1. `list_collections` when no collection was named — and `whoami` when nothing
   is visible at all.
2. `search` with the `name` of a collection (not its display name). Keep the
   `query_response_id` of the answer.
3. `get_document_content` with a hit's technical `collection_name` and
   `text_id`; while `next_cursor` is set, call it again with only `cursor`.
4. `generate_answer` with that `query_response_id` for an answer with numbered
   citations.

- `rewrite_query` turns a follow-up question plus `{user, assistant}` history
  turns into a standalone search query first.
- `list_search_history` / `get_search` re-read a stored search instead of
  paying for it again; `hit_offset` pages its hits.
- Nothing here writes to the index: no upload, no indexing, no deletion.
  `search` and `generate_answer` do write to the account's search history.
"""

SHARED_HTTP_INSTRUCTIONS = """\
Semantic Search Engine: hybrid search and document reading over indexed
collections. This HTTP deployment uses one shared upstream account.

Order of work:
1. `list_collections` when no collection was named — and `whoami` when nothing
   is visible at all.
2. `search` with the technical `name` of a collection.
3. `get_document_content` with a hit's `collection_name` and `text_id`; follow
   `next_cursor` by calling the tool with only `cursor`.
4. `rewrite_query` accepts chronological `{user, assistant}` turns before a
   follow-up search.

Stored-search reads and answer generation are disabled on a shared account so
one caller cannot read another caller's history. Nothing writes to the index.
"""


def _instructions(config: MCPConfig) -> str:
    if config.instructions:
        return config.instructions
    return (
        DEFAULT_INSTRUCTIONS
        if config.history_tools_enabled
        else SHARED_HTTP_INSTRUCTIONS
    )


def build_server(
    config: MCPConfig,
    connection: SSEConnection | ConnectionProvider,
) -> MCPServer:
    """Build the SDK server, its tools and (over HTTP) its bearer auth."""
    connections = (
        connection
        if isinstance(connection, ConnectionProvider)
        else ConnectionProvider(config, connection)
    )
    server = MCPServer(
        name=SERVER_NAME,
        title="Semantic Search Engine",
        description=(
            "Search, document reading and RAG answers over the collections "
            "of a Semantic Search Engine deployment"
        ),
        instructions=_instructions(config),
        version=__version__,
        log_level=config.log_level,  # type: ignore[arg-type]
        token_verifier=token_verifier(config, connections),
        auth=auth_settings(config),
    )
    register_all(server, config, connections)
    return server


def configure_logging(level: str) -> None:
    """Send the server and SDK logs to stderr, including on stdio."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _config_from_args(
    args: argparse.Namespace, environ: Mapping[str, str] | None = None
) -> MCPConfig:
    """Merge CLI values into the environment before any validation runs."""
    env = dict(os.environ if environ is None else environ)
    overrides = {
        "transport": "SSE_MCP_TRANSPORT",
        "host": "SSE_MCP_HTTP_HOST",
        "port": "SSE_MCP_HTTP_PORT",
        "path": "SSE_MCP_HTTP_PATH",
        "log_level": "SSE_MCP_LOG_LEVEL",
    }
    for argument, variable in overrides.items():
        value = getattr(args, argument)
        if value is not None:
            env[variable] = str(value)
    return load_config(env)


def _check(connection: ConnectionLike) -> int:
    """Probe the deployment once; report an error instead of a traceback."""
    try:
        health = connection.health()
        collections = connection.call(
            "list_collections", connection.client.list_collections
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary, no traceback
        print(f"sse-mcp --check: FAILED — {exc}", file=sys.stderr)
        return 1
    visible = [
        item.name
        for item in collections
        if connection.config.collection_allowed(item.name)
    ]
    print(
        json.dumps(
            {
                "health": health,
                "visible_collections": visible,
                "filtered_by_allowlist": bool(connection.config.allow_collections),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sse-mcp",
        description=(
            "Model Context Protocol server of a Semantic Search Engine "
            "deployment. See README.md for all environment variables."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        help="override SSE_MCP_TRANSPORT",
    )
    parser.add_argument("--host", help="override SSE_MCP_HTTP_HOST")
    parser.add_argument("--port", type=int, help="override SSE_MCP_HTTP_PORT")
    parser.add_argument("--path", help="override SSE_MCP_HTTP_PATH")
    parser.add_argument(
        "--log-level",
        choices=tuple(level.lower() for level in LOG_LEVELS),
        help="override SSE_MCP_LOG_LEVEL",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="log in, probe healthz and list allowed collections, then exit",
    )
    parser.add_argument(
        "--version", action="version", version=f"sse-mcp {__version__}"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the server and return a process exit code."""
    args = _parser().parse_args(argv)
    try:
        config = _config_from_args(args)
    except MCPConfigError as exc:
        print(f"sse-mcp: {exc}", file=sys.stderr)
        return 2

    if args.check and config.auth_passthrough:
        print(
            "sse-mcp --check: passthrough mode has no server credential; "
            "probe /healthz directly and validate a caller token through MCP",
            file=sys.stderr,
        )
        return 2

    try:
        default_connection = (
            None if config.auth_passthrough else SSEConnection(config)
        )
        connections = ConnectionProvider(config, default_connection)
    except Exception as exc:  # noqa: BLE001 - startup errors stay readable
        print(
            f"sse-mcp: could not initialise the upstream client: {exc}",
            file=sys.stderr,
        )
        return 2
    configure_logging(config.log_level)
    for warning in config.warnings:
        logger.warning("%s", warning)

    if args.check:
        try:
            if default_connection is None:  # narrowed above, for type checkers
                return 2
            return _check(default_connection)
        finally:
            connections.close()

    try:
        server = build_server(config, connections)
    except Exception as exc:  # noqa: BLE001 - startup errors must stay readable
        connections.close()
        print(f"sse-mcp: could not initialise the server: {exc}", file=sys.stderr)
        return 2
    logger.info("sse-mcp %s: %s", __version__, config.describe())
    try:
        if config.is_http:
            logger.info(
                "listening on http://%s:%d%s (auth=%s)",
                config.http_host,
                config.http_port,
                config.http_path,
                config.http_auth_mode,
            )
            server.run(
                STREAMABLE_HTTP,
                host=config.http_host,
                port=config.http_port,
                streamable_http_path=config.http_path,
            )
        else:
            server.run(STDIO)
    except KeyboardInterrupt:  # pragma: no cover - a client which goes away
        pass
    finally:
        connections.close()
    return 0


if __name__ == "__main__":  # also supports `python -m sse_mcp.server`
    raise SystemExit(main())
