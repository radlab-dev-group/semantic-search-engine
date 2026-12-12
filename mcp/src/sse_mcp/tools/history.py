"""
tools/history.py
----------------

Allowed searches of the current upstream account, with history pagination and
hit-window pagination.  Passthrough HTTP gives each caller a distinct account;
shared-token deployments intentionally share the configured service account.
"""

from __future__ import annotations

from ..client import ConnectionLike
from ..config import MCPConfig
from ..errors import tool_error
from ..projection import ToolResult, project_history, project_search_detail
from .scope import require_history_allowed, resolve_collection
from .spec import ToolSpec


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
    def list_search_history(
        collection: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> ToolResult:
        """Allowed stored searches, filtered before limit/offset are applied."""
        name = resolve_collection(config, collection, required=False)
        if offset < 0:
            raise tool_error("`offset` cannot be negative")
        if limit is not None and limit < 1:
            raise tool_error("`limit` must be at least 1")
        entries = connection.call(
            "list_search_history",
            lambda: connection.client.list_search_history(name or None),
            collection=name or None,
        )
        return project_history(entries, config, limit=limit, offset=offset)

    def get_search(
        query_response_id: int,
        hit_offset: int = 0,
        hit_limit: int | None = None,
    ) -> ToolResult:
        """One allowed stored search and a bounded window of its hits."""
        if isinstance(query_response_id, bool) or query_response_id < 1:
            raise tool_error("`query_response_id` must be a positive integer")
        if hit_offset < 0:
            raise tool_error("`hit_offset` cannot be negative")
        if hit_limit is not None and hit_limit < 1:
            raise tool_error("`hit_limit` must be at least 1")
        entry = connection.call(
            "get_search",
            lambda: connection.client.get_search_history(query_response_id),
        )
        require_history_allowed(config, entry)
        return project_search_detail(
            entry, config, hit_offset=hit_offset, hit_limit=hit_limit
        )

    return [
        ToolSpec(
            name="list_search_history",
            title="List search history",
            description=(
                "Allowed searches of this account, newest first. Disallowed "
                "and mixed-collection entries are filtered out BEFORE "
                "`offset`/`limit`; `next_offset` continues the list. Read one "
                "search and page its hits with `get_search`."
            ),
            fn=list_search_history,
        ),
        ToolSpec(
            name="get_search",
            title="Read one stored search",
            description=(
                "One allowed stored search by `query_response_id`, with its "
                "answers and a page of hits. Use `hit_offset` and `hit_limit` "
                "to page large results; follow `next_hit_offset` when present."
            ),
            fn=get_search,
        ),
    ]
