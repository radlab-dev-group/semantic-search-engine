"""
tools/spec.py
-------------

What one tool is: a name, a description, the callable and its annotations.

The descriptions are the documentation a model reads before it decides to call
something, so they say what to try next rather than restating the signature.
The annotations are what a client acts on: Copilot's code review calls only
tools annotated ``readOnlyHint``, and a repository-configured server runs
without an approval prompt — which is why every tool here carries them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mcp_types import ToolAnnotations

from ..projection import ToolResult


@dataclass(frozen=True)
class ToolSpec:
    """One tool of the server, ready to be handed to ``MCPServer``."""

    name: str
    description: str
    fn: Callable[..., ToolResult]
    title: str = ""
    read_only: bool = True
    idempotent: bool = True


def annotations_for(spec: ToolSpec) -> ToolAnnotations:
    """MCP annotations of a spec.

    ``openWorldHint`` is true everywhere: the corpus lives behind the API, not
    in this process.  ``search`` and ``generate_answer`` are read-only with
    respect to the corpus even though each writes a row of the search history.
    """
    return ToolAnnotations(
        title=spec.title or spec.name,
        read_only_hint=spec.read_only,
        destructive_hint=not spec.read_only,
        idempotent_hint=spec.idempotent,
        open_world_hint=True,
    )
