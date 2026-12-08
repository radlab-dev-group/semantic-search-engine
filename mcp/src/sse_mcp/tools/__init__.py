"""
tools — the registry
--------------------

One module per area, each returning the :class:`~sse_mcp.tools.spec.ToolSpec`
of its tools bound to the configuration and the connection, and
:func:`register_all` handing them to the server.

The split matters for the read-only build: the write tools of the plan live in
their own module and are registered behind one flag, so nothing else has to be
touched when they arrive.

:func:`_runner` is the one place a tool body meets the protocol.  A body
returns a :class:`~sse_mcp.projection.ToolResult` — text plus payload — and the
runner turns it into a ``CallToolResult``, which is what keeps the text block
readable instead of a JSON dump of both fields.  It also publishes the *body's*
signature, so the input schema the model reads is the one written in
``tools/``, and it is where the evaluation layer of the plan will hook in.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, get_type_hints

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from ..client import SSEConnection
from ..config import MCPConfig
from ..projection import ToolResult
from .collections import build as build_collections
from .generation import build as build_generation
from .history import build as build_history
from .metadata import build as build_metadata
from .search import build as build_search
from .system import build as build_system
from .spec import ToolSpec, annotations_for

#: The areas, in the order their tools are registered.
BUILDERS = (
    build_collections,
    build_search,
    build_generation,
    build_metadata,
    build_history,
    build_system,
)

__all__ = [
    "BUILDERS",
    "ToolSpec",
    "annotations_for",
    "register_all",
]


def _runner(spec: ToolSpec) -> Callable[..., CallToolResult]:
    """The callable registered for one spec.

    It keeps the signature of the body (annotations resolved, return type
    ``CallToolResult`` so the SDK publishes no output schema and passes the
    result through) and converts the body's answer into content plus
    structured content.
    """
    inner = spec.fn
    signature = inspect.signature(inner)
    try:
        hints: dict[str, Any] = get_type_hints(inner)
    except Exception:  # pragma: no cover - an annotation nothing resolves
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
        result = inner(**arguments)
        if not isinstance(result, ToolResult):
            return result
        return CallToolResult(
            content=[TextContent(type="text", text=result.text)],
            structured_content=result.payload,
        )

    run.__name__ = spec.name
    run.__qualname__ = getattr(inner, "__qualname__", spec.name)
    run.__doc__ = inner.__doc__
    run.__annotations__ = annotations
    run.__signature__ = inspect.Signature(
        parameters, return_annotation=CallToolResult
    )
    return run


def register_all(
    server: MCPServer, config: MCPConfig, connection: SSEConnection
) -> list[str]:
    """Register every read tool; returns their names, in order."""
    specs: list[ToolSpec] = []
    for builder in BUILDERS:
        specs.extend(builder(config, connection))
    for spec in specs:
        server.add_tool(
            _runner(spec),
            name=spec.name,
            title=spec.title or spec.name,
            description=spec.description,
            annotations=annotations_for(spec),
        )
    return [spec.name for spec in specs]
