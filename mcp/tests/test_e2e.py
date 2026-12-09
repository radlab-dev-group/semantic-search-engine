"""
test_e2e.py
-----------

One pass over a live deployment: log in, list the collections, search, read a
document.  Skipped without ``SSE_E2E_HOST``; with credentials in the
environment it is the cheapest way to know a deployment still answers.
``SSE_E2E_HOST`` is the API the server talks to, so it doubles as
``SSE_API_HOST`` for this one pass.

    SSE_E2E_HOST=http://localhost:8271 SSE_MCP_USERNAME=u SSE_MCP_PASSWORD=p \
        python -m pytest tests/test_e2e.py
"""

from __future__ import annotations

import asyncio
import os
import pytest

from sse_mcp.client import SSEConnection
from sse_mcp.config import load_config
from sse_mcp.server import build_server

pytestmark = pytest.mark.e2e


@pytest.fixture
def live():
    """A connection to the deployment named by ``SSE_E2E_HOST``."""
    host = os.environ.get("SSE_E2E_HOST")
    if not host:
        pytest.skip("SSE_E2E_HOST is not set")
    config = load_config(
        {
            **os.environ,
            "SSE_API_HOST": host,
            "SSE_MCP_TRANSPORT": "stdio",
        }
    )
    connection = SSEConnection(config)
    yield config, connection
    connection.close()


def test_whoami_and_the_whole_read_path(live) -> None:
    config, connection = live
    server = build_server(config, connection)

    whoami = asyncio.run(server.call_tool("whoami", {}))
    assert whoami.structured_content["visible_collection_count"] >= 0

    collections = asyncio.run(server.call_tool("list_collections", {}))
    names = [
        entry["name"] for entry in collections.structured_content["collections"]
    ]
    if not names:
        pytest.skip("the account sees no collection")

    documents = asyncio.run(
        server.call_tool("list_documents", {"collection": names[0]})
    )
    assert documents.structured_content["total"] >= 0

    search = asyncio.run(
        server.call_tool(
            "search", {"query": "the", "collection": names[0], "max_results": 3}
        )
    )
    payload = search.structured_content
    assert payload["query_response_id"] is not None
    assert payload["total"] >= 0

    if payload["hits"]:
        content = asyncio.run(
            server.call_tool(
                "get_document_content",
                {
                    "collection": names[0],
                    "text_id": payload["hits"][0]["text_id"],
                    "max_pages": 1,
                },
            )
        )
        assert content.structured_content["document_name"]
