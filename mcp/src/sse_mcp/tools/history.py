"""
tools/history.py
----------------

The searches this account already ran, with their hits and answers.

Every search and every generation writes a row, so the history is both an
audit trail and the cheapest way to re-read a result without paying for the
search again.  ``delete_search_history`` is the only write in this area and
this build does not expose it.
"""

from __future__ import annotations

from ..client import SSEConnection
from ..config import MCPConfig
from ..projection import (
    ToolResult,
    project_history,
    project_search_detail,
)
from .scope import resolve_collection
from .spec import ToolSpec


def build(config: MCPConfig, connection: SSEConnection) -> list[ToolSpec]:
    """The reads over the search history."""

    def list_search_history(
        collection: str | None = None, limit: int | None = None
    ) -> ToolResult:
        """Stored searches of this account, newest first as the API serves them."""
        name = resolve_collection(config, collection, required=False)
        entries = connection.call(
            "list_search_history",
            lambda: connection.client.list_search_history(name or None),
            collection=name or None,
        )
        return project_history(entries, config, limit=limit)

    def get_search(query_response_id: int) -> ToolResult:
        """One stored search, its hits and its answers."""
        entry = connection.call(
            "get_search",
            lambda: connection.client.get_search_history(int(query_response_id)),
        )
        return project_search_detail(entry, config)

    return [
        ToolSpec(
            name="list_search_history",
            title="List search history",
            description=(
                "Searches this account ran before, newest first, each with its "
                "hits and generated answers. `collection` narrows it, `limit` "
                "caps it (SSE_MCP_MAX_HISTORY_ENTRIES is the ceiling). Read a "
                "single one in full with `get_search`."
            ),
            fn=list_search_history,
        ),
        ToolSpec(
            name="get_search",
            title="Read one stored search",
            description=(
                "One stored search by its `query_response_id`, with the hits "
                "and the answers generated for it — cheaper than searching "
                "again when the same question comes back."
            ),
            fn=get_search,
        ),
    ]
