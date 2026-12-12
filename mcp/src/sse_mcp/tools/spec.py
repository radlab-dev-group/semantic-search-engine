"""
tools/spec.py
-------------

What one tool is: a name, a description, the callable and its annotations.

The descriptions are the documentation a model reads before it decides to call
something, so they say what to try next rather than restating the signature.
Annotations describe observable side effects truthfully: persisting a search
or an answer is a write even when the document index itself is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mcp.types import ToolAnnotations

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
    #: Independent of read_only: writing a history row is not destructive.
    #: None of the current tools deletes or overwrites corpus data.
    destructive: bool = False


def annotations_for(spec: ToolSpec) -> ToolAnnotations:
    """MCP annotations following the specification's default semantics."""
    return ToolAnnotations(
        title=spec.title or spec.name,
        read_only_hint=spec.read_only,
        destructive_hint=spec.destructive,
        idempotent_hint=spec.idempotent,
        open_world_hint=True,
    )
