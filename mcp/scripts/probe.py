#!/usr/bin/env python
"""
probe.py
--------

One command which answers "does the search work?", because a deployment has
two halves and either one can be the one which is down.

    # the server a client talks to (streamable HTTP)
    mcp/.venv/bin/python mcp/scripts/probe.py

    # the API behind it, with no server in between
    mcp/.venv/bin/python mcp/scripts/probe.py --in-process

    # a specific question and corpus
    mcp/.venv/bin/python mcp/scripts/probe.py \\
        --query "zasady pisania zgodnie z tonem marki" \\
        --collection ing_demo_ing_principles_amsterdam

The MCP half initialises a session, lists the tools and calls ``search`` over
``SSE_MCP_HTTP_*`` (or ``--mcp``).  The in-process half builds the very same
tools out of the environment ``sse-mcp`` reads and calls them directly, which
is how a server which is not published is probed.

Both halves report the steps and the hits.  The exit code judges the *steps*,
not the relevance: a corpus which holds nothing about the query still proves
that both legs ran.  ``--json`` answers for a machine instead.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable

#: A search of a corpus which knows nothing about it still answers; this is
#: the query of a probe which has to ask for something.
DEFAULT_QUERY = "the"

#: Seconds a single tool call may take before the probe gives up on it.
DEFAULT_TIMEOUT = 120.0


@dataclass
class Check:
    """One step of the probe."""

    name: str
    ok: bool
    detail: str = ""


# --- the two ways in ---------------------------------------------------------
def _mcp_url(args: argparse.Namespace) -> str:
    """The URL of the published server, from the arguments or the env."""
    if args.mcp:
        return args.mcp
    if os.environ.get("SSE_MCP_PUBLIC_URL"):
        return str(os.environ["SSE_MCP_PUBLIC_URL"])
    # A server bound to every interface is reached through the loopback.
    host = os.environ.get("SSE_MCP_HTTP_HOST") or "127.0.0.1"
    try:
        wildcard = ipaddress.ip_address(host.strip("[]")).is_unspecified
    except ValueError:
        wildcard = host == "*"
    if wildcard:
        host = "127.0.0.1"
    elif ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = os.environ.get("SSE_MCP_HTTP_PORT") or "8272"
    path = os.environ.get("SSE_MCP_HTTP_PATH") or "/mcp"
    return f"http://{host}:{port}/{path.strip('/')}"


def _bearer_token() -> str:
    """Caller token for an authenticated MCP endpoint, never from argv."""
    explicit = os.environ.get("SSE_MCP_PROBE_TOKEN", "").strip()
    if explicit:
        return explicit
    passthrough = os.environ.get("SSE_MCP_PASSTHROUGH_AUTH", "").lower()
    if passthrough in ("1", "true", "yes", "on"):
        return os.environ.get("SSE_API_TOKEN", "").strip()
    return os.environ.get("SSE_MCP_AUTH_TOKEN", "").strip()


async def _over_mcp(url: str, args: argparse.Namespace) -> tuple[list[Check], dict]:
    """Probe a published server over streamable HTTP."""
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    checks: list[Check] = []
    token = _bearer_token()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    # Keep long-lived SSE reads open while bounding all other HTTP operations.
    timeout = httpx2.Timeout(30.0, read=300.0)
    async with httpx2.AsyncClient(headers=headers, timeout=timeout) as http_client:
        async with streamable_http_client(url, http_client=http_client) as (
            read,
            write,
        ):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                info = init.server_info
                checks.append(
                    Check(
                        "initialize",
                        True,
                        f"{getattr(info, 'name', '?')} "
                        f"{getattr(info, 'version', '?')} at {url}",
                    )
                )
                names = [tool.name for tool in (await session.list_tools()).tools]
                checks.append(
                    Check("tools/list", "search" in names, f"{len(names)} tools")
                )
                report = await _steps(session.call_tool, args, checks)
    return checks, report


async def _in_process(args: argparse.Namespace) -> tuple[list[Check], dict]:
    """Probe the API through the tools of this checkout, no server in between."""
    from sse_mcp.client import SSEConnection
    from sse_mcp.config import load_config
    from sse_mcp.server import build_server

    connection = SSEConnection(load_config())
    try:
        server = build_server(connection.config, connection)

        async def call_tool(name: str, arguments: dict, **_: Any) -> Any:
            # ``MCPServer.call_tool`` takes no timeout; the MCP client does.
            return await server.call_tool(name, arguments)

        checks = [
            Check(
                "config",
                True,
                f"{connection.config.api_host} "
                f"(language {connection.config.api_language}, "
                f"credentials: {connection.config.credential_source})",
            )
        ]
        report = await _steps(call_tool, args, checks)
    finally:
        connection.close()
    return checks, report


# --- the steps both of them run ----------------------------------------------
async def _steps(
    call_tool: Callable[..., Awaitable[Any]],
    args: argparse.Namespace,
    checks: list[Check],
) -> dict:
    """``list_collections``, ``search`` and the hits, appended to ``checks``."""
    collections = list(args.collection)
    if not collections and args.default_collection:
        collections = [args.default_collection]
    if not collections:
        listed = await call_tool("list_collections", {})
        payload = getattr(listed, "structured_content", None) or {}
        collections = [
            entry.get("name") for entry in payload.get("collections", []) if entry
        ]
        checks.append(
            Check(
                "list_collections",
                not getattr(listed, "is_error", False),
                f"{len(collections)} visible: {', '.join(collections) or '-'}",
            )
        )

    if len(collections) > 1:
        target: dict[str, Any] = {"collections": collections}
    elif collections:
        target = {"collection": collections[0]}
    else:
        target = {}

    arguments: dict[str, Any] = {
        "query": args.query,
        "max_results": args.max_results,
        **target,
    }
    searched = await call_tool(
        "search", arguments, read_timeout_seconds=args.timeout
    )
    payload = getattr(searched, "structured_content", None) or {}
    text = getattr(searched, "content", None)
    failed = bool(getattr(searched, "is_error", False))
    checks.append(
        Check(
            "search",
            not failed,
            f"{payload.get('total', 0)} hit(s) for {args.query!r} in "
            f"`{', '.join(collections) or args.default_collection or '-'}`"
            + (
                f" (query_response_id={payload.get('query_response_id')})"
                if payload.get("query_response_id") is not None
                else ""
            ),
        )
    )
    return {
        "arguments": arguments,
        "failed": failed,
        "error": text[0].text if failed and text else "",
        "total": payload.get("total"),
        "returned": payload.get("returned"),
        "dropped": payload.get("dropped_hits"),
        "query_response_id": payload.get("query_response_id"),
        "collection_names": payload.get("collection_names"),
        "hits": [
            {
                "collection": hit.get("collection_name"),
                "collection_label": hit.get("collection_label"),
                "document": hit.get("document_name"),
                "page": hit.get("page_number"),
                "score": hit.get("score"),
                "text_id": hit.get("text_id"),
                "excerpt": (hit.get("text") or "")[:160],
            }
            for hit in payload.get("hits", [])
        ],
    }


# --- the report --------------------------------------------------------------
def _print(checks: list[Check], report: dict, as_json: bool) -> None:
    """The steps, then the hits; or the whole thing as JSON."""
    if as_json:
        print(
            json.dumps(
                {"checks": [asdict(check) for check in checks], "search": report},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    for check in checks:
        mark = "ok  " if check.ok else "FAIL"
        print(f"{mark}  {check.name:<16} {check.detail}")
    hits = report.get("hits") or []
    print()
    if report.get("failed"):
        print(f"search answered an error:\n{report.get('error', '')}")
    if not hits:
        print(
            "No hit. The call answered, so the legs ran; the corpus holds "
            "nothing about this query."
        )
        return
    print(
        f"{report.get('returned')} of {report.get('total')} hit(s); "
        f"collection_names: {report.get('collection_names') or '-'}"
    )
    for index, hit in enumerate(hits, start=1):
        where = f"{hit['document']}"
        if hit.get("page") is not None:
            where += f", p.{hit['page']}"
        if hit.get("collection"):
            where += f" [{hit['collection']}]"
        if hit.get("score") is not None:
            where += f", score {hit['score']}"
        print(f"  [{index}] {where}")
        print(f"      {hit['excerpt']}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probe.py",
        description="Does the search of a deployment work?  Checks the steps "
        "and prints the hits.",
    )
    parser.add_argument(
        "--mcp", help="URL of the published server (default: SSE_MCP_HTTP_*)"
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="probe the API through sse_mcp itself, with no server in between",
    )
    parser.add_argument("--query", default=DEFAULT_QUERY, help="what to search for")
    parser.add_argument(
        "--collection",
        action="append",
        default=[],
        help="a collection to search; repeat for several. Without it the "
        "probe searches SSE_MCP_DEFAULT_COLLECTION, or every visible one",
    )
    parser.add_argument(
        "--max-results", type=int, default=5, help="hits to ask for (default 5)"
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per call"
    )
    parser.add_argument("--json", action="store_true", help="answer as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the probe; 0 when every step answered, 1 on a failed one, 2 otherwise."""
    args = _parser().parse_args(argv)
    args.default_collection = os.environ.get("SSE_MCP_DEFAULT_COLLECTION", "")
    url = _mcp_url(args)
    try:
        if args.in_process:
            checks, report = asyncio.run(_in_process(args))
        else:
            checks, report = asyncio.run(_over_mcp(url, args))
    except Exception as exc:  # noqa: BLE001 - a dead server is a finding
        print(f"probe.py: {url} did not answer: {exc}", file=sys.stderr)
        return 2
    _print(checks, report, args.json)
    return 0 if all(check.ok for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
