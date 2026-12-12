"""
tools/scope.py
--------------

Collection resolution and the single allowlist policy for direct and indirect
reads (search history, generation, templates and filter options).
"""

from __future__ import annotations

from typing import Any

from sse_lib import SearchHistory

from ..config import MCPConfig
from ..errors import tool_error


def resolve_collection(
    config: MCPConfig, given: str | None = None, *, required: bool = True
) -> str:
    """The collection name of a call, or the configured default."""
    name = str(given or "").strip() or config.default_collection
    if not name:
        if not required:
            return ""
        raise tool_error(
            "`collection` is required: SSE_MCP_DEFAULT_COLLECTION is not set "
            "— call `list_collections` and pass one of its `name` values"
        )
    if not config.collection_allowed(name):
        raise tool_error(
            f"Collection `{name}` is not in SSE_MCP_ALLOW_COLLECTIONS "
            f"({', '.join(config.allow_collections)})"
        )
    return name


def resolve_collections(config: MCPConfig, given: list[str] | None) -> list[str]:
    """Resolve all collections, rejecting a partially disallowed selection."""
    names: list[str] = []
    for entry in given or []:
        name = str(entry or "").strip()
        if name and name not in names:
            names.append(name)
    if not names:
        raise tool_error(
            "`collections` is empty — pass at least one name from "
            "`list_collections`, or use `collection` for a single one"
        )
    denied = [name for name in names if not config.collection_allowed(name)]
    if denied:
        raise tool_error(
            "Every requested collection must be allowed; denied: "
            f"{', '.join(denied)} — SSE_MCP_ALLOW_COLLECTIONS contains "
            f"{', '.join(config.allow_collections)}"
        )
    return names


def history_collection_names(entry: SearchHistory) -> list[str]:
    """All collections touched by a search, including legacy multi searches."""
    names: list[str] = []
    query_options = (
        entry.query_options if isinstance(entry.query_options, dict) else {}
    )
    candidates = [
        *entry.collection_names,
        *(query_options.get("collection_names") or []),
        entry.collection_name,
    ]
    for name in candidates:
        cleaned = str(name or "").strip()
        if cleaned and cleaned not in names:
            names.append(cleaned)
    # Very old rows can lack collection_names while hits carry their origin.
    try:
        for hit in entry.hits:
            cleaned = str(hit.collection_name or "").strip()
            if cleaned and cleaned not in names:
                names.append(cleaned)
    except (AttributeError, TypeError, ValueError):
        pass
    return names


def history_allowed(config: MCPConfig, entry: SearchHistory) -> bool:
    """True only when every named origin is allowed.

    A legacy row which names no collection is denied while an allowlist is
    active: without provenance it cannot be proven safe to expose.
    """
    if not config.allow_collections:
        return True
    names = history_collection_names(entry)
    return bool(names) and all(config.collection_allowed(name) for name in names)


def require_history_allowed(config: MCPConfig, entry: SearchHistory) -> None:
    if not history_allowed(config, entry):
        raise tool_error(
            "No allowed stored search with that `query_response_id` — call "
            "`list_search_history` for the searches this server may read"
        )


def filter_templates(config: MCPConfig, templates: dict[str, Any]) -> dict[str, Any]:
    """Apply the same boundary to template collections."""
    if not config.allow_collections:
        return templates
    return {
        name: entries
        for name, entries in templates.items()
        if config.collection_allowed(name)
    }
