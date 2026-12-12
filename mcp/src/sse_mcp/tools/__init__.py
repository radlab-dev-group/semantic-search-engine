"""
tools — the registry
--------------------

One module per area.  ``_runner`` preserves the tool body's signature for the
MCP input schema, bounds both answer representations and converts the result
into ``CallToolResult``.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, get_type_hints

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from ..client import ConnectionLike
from ..config import MCPConfig
from ..projection import finalize_result
from .collections import build as build_collections
from .generation import build as build_generation
from .history import build as build_history
from .metadata import build as build_metadata
from .search import build as build_search
from .spec import ToolSpec, annotations_for
from .system import build as build_system

BUILDERS = (
    build_collections,
    build_search,
    build_generation,
    build_metadata,
    build_history,
    build_system,
)

__all__ = ["BUILDERS", "ToolSpec", "annotations_for", "register_all"]


def _runner(spec: ToolSpec, config: MCPConfig) -> Callable[..., CallToolResult]:
    inner = spec.fn
    signature = inspect.signature(inner)
    try:
        hints: dict[str, Any] = get_type_hints(inner)
    except Exception:  # pragma: no cover - defensive fallback for annotations
        hints = dict(getattr(inner, "__annotations__", {}))
    parameters = [
        parameter.replace(annotation=hints.get(name, parameter.annotation))
        for name, parameter in signature.parameters.items()
    ]
    annotations = {
        name: hints.get(name, parameter.annotation)
        for name, parameter in signature.parameters.items()
    }
    annotations["return"] = CallToolResult

    def run(**arguments: Any) -> CallToolResult:
        result = finalize_result(inner(**arguments), config)
        return CallToolResult(
            content=[TextContent(type="text", text=result.text)],
            structured_content=result.payload,
        )

    run.__name__ = spec.name
    run.__qualname__ = getattr(inner, "__qualname__", spec.name)
    run.__doc__ = inner.__doc__
    run.__annotations__ = annotations
    run.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters, return_annotation=CallToolResult
    )
    return run


def register_all(
    server: MCPServer, config: MCPConfig, connection: ConnectionLike
) -> list[str]:
    """Register the read/search/RAG tools; return their names in order."""
    specs: list[ToolSpec] = []
    for builder in BUILDERS:
        specs.extend(builder(config, connection))
    if not config.history_tools_enabled:
        stored_search_tools = {
            "list_search_history",
            "get_search",
            "generate_answer",
        }
        specs = [spec for spec in specs if spec.name not in stored_search_tools]
    for spec in specs:
        server.add_tool(
            _runner(spec, config),
            name=spec.name,
            title=spec.title or spec.name,
            description=spec.description,
            annotations=annotations_for(spec),
        )
    return [spec.name for spec in specs]
