"""
server.py
---------

Entry point: the server, the transport and the log.

``python -m sse_mcp`` speaks stdio, which is what a client spawns; ``sse-mcp
--transport http`` publishes the streamable-HTTP endpoint instead.  Logs go to
**stderr only** — over stdio, stdout is the JSON-RPC channel and one stray
print breaks the session.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from typing import Sequence

from mcp.server.mcpserver import MCPServer

from . import __version__
from .client import SSEConnection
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

#: Handed to the client as the server instructions when the environment does
# not carry its own.  It is the only place the model is told the order of work.
DEFAULT_INSTRUCTIONS = """\
Semantic Search Engine: hybrid search over indexed documents, and answers
generated from what the search finds.

Order of work:
1. `list_collections` when no collection was named — and `whoami` when nothing
   is visible at all.
2. `search` with the `name` of a collection (not its display name). Keep the
   `query_response_id` of the answer.
3. `get_document_content` with a hit's `text_id` to read more around one hit;
   follow `next_page` while `truncated` is set.
4. `generate_answer` with that `query_response_id` for an answer with numbered
   citations.

- `rewrite_query` turns a follow-up question into a standalone search first.
- `list_search_history` / `get_search` re-read a stored search instead of
  paying for it again.
- Nothing here writes to the index: no upload, no indexing, no deletion.
"""


def build_server(config: MCPConfig, connection: SSEConnection) -> MCPServer:
    """A server with every read tool registered."""
    server: MCPServer = MCPServer(
        name=SERVER_NAME,
        title="Semantic Search Engine",
        description=(
            "Read-only search, document reading and RAG answers over the "
            "collections of a Semantic Search Engine deployment"
        ),
        instructions=config.instructions or DEFAULT_INSTRUCTIONS,
        version=__version__,
        log_level=config.log_level,  # type: ignore[arg-type]
    )
    register_all(server, config, connection)
    return server


def configure_logging(level: str) -> None:
    """Send the log of the server and of the SDK to stderr.

    The ``MCPServer`` constructor installs its own handlers with a plain
    ``basicConfig``.  ``force`` replaces them, so the log line carries the
    logger name and the timestamp whichever of the two runs first.
    """
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _override(config: MCPConfig, args: argparse.Namespace) -> MCPConfig:
    """Apply the command line over the environment."""
    changes: dict[str, object] = {}
    if args.transport:
        changes["transport"] = STREAMABLE_HTTP if args.transport == "http" else STDIO
    if args.host:
        changes["http_host"] = args.host
    if args.port:
        changes["http_port"] = args.port
    if args.path:
        changes["http_path"] = "/" + args.path.strip("/")
    if args.log_level:
        changes["log_level"] = args.log_level.upper()
    return replace(config, **changes) if changes else config


def _check(connection: SSEConnection) -> int:
    """Probe the deployment once and report; ``sse-mcp --check``."""
    try:
        health = connection.health()
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        print(f"healthz: FAILED — {exc}", file=sys.stderr)
        return 1
    collections = connection.call(
        "list_collections", connection.client.list_collections
    )
    print(
        json.dumps(
            {
                "health": health,
                "visible_collections": [item.name for item in collections],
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
            "Read-only Model Context Protocol server of a Semantic Search "
            "Engine deployment. Everything is configurable through the "
            "environment; see the README for the table of variables."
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
        help="log in, probe /api/healthz and list the collections, then exit",
    )
    parser.add_argument(
        "--version", action="version", version=f"sse-mcp {__version__}"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the server; returns the exit code."""
    args = _parser().parse_args(argv)
    try:
        config = _override(load_config(), args)
    except MCPConfigError as exc:
        print(f"sse-mcp: {exc}", file=sys.stderr)
        return 2

    connection = SSEConnection(config)
    configure_logging(config.log_level)
    for warning in config.warnings:
        logger.warning("%s", warning)

    if args.check:
        try:
            return _check(connection)
        finally:
            connection.close()

    server = build_server(config, connection)
    logger.info("sse-mcp %s: %s", __version__, config.describe())
    try:
        if config.is_http:
            logger.info(
                "listening on http://%s:%d%s",
                config.http_host,
                config.http_port,
                config.http_path,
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
        connection.close()
    return 0
