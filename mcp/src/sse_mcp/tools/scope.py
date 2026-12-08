"""
tools/scope.py
--------------

Which collection a call is aimed at.

A model knows the display name it read in an answer and the identifier the API
stores, and it mixes them up constantly.  ``SSE_MCP_DEFAULT_COLLECTION`` covers
the deployment which has one corpus, ``SSE_MCP_ALLOW_COLLECTIONS`` keeps a
shared server off the rest of the organisation, and both failures are answered
with the name of the tool which lists what is allowed.
"""

from __future__ import annotations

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
    """The collections of a multi-collection search, blanks and dups dropped."""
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
    allowed = [name for name in names if config.collection_allowed(name)]
    if not allowed:
        raise tool_error(
            f"None of {', '.join(names)} is in SSE_MCP_ALLOW_COLLECTIONS "
            f"({', '.join(config.allow_collections)})"
        )
    return allowed
