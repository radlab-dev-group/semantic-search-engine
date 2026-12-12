"""
tools/metadata.py
-----------------

Deployment metadata.  ``filter_options`` and ``question_templates`` can carry
collection-derived values, so an active allowlist rebuilds/filter them rather
than forwarding organisation-wide data verbatim.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from ..client import ConnectionLike
from ..config import MCPConfig
from ..projection import ToolResult, project_mapping
from .scope import filter_templates
from .spec import ToolSpec


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
    def list_filter_options() -> ToolResult:
        """Metadata used to build filter drop-downs, within the allowlist."""
        options = connection.call(
            "list_filter_options", connection.client.list_filter_options
        )
        if config.allow_collections:
            collections = connection.call(
                "list_collections", connection.client.list_collections
            )
            names = [
                item.name
                for item in collections
                if config.collection_allowed(item.name)
            ]
            categories: set[str] = set()
            for name in names:
                values = connection.call(
                    "list_categories",
                    partial(connection.client.list_categories, name),
                    collection=name,
                )
                categories.update(
                    str(value).strip()
                    for value in values
                    if str(value or "").strip()
                )
            # Only these fields are part of the endpoint contract.  Unknown
            # future organisation-wide fields are denied by default.
            scoped: dict[str, Any] = {
                "templates": filter_templates(
                    config, dict(options.get("templates") or {})
                ),
                "urls": [],
                "categories": sorted(categories),
                "chunking_defaults": options.get("chunking_defaults") or {},
                "filtered_by_allowlist": True,
            }
            options = scoped
        return project_mapping(
            options,
            "Metadata fields a search can be filtered by",
            max_chars=config.total_char_budget,
        )

    def list_question_templates() -> ToolResult:
        """Allowed question templates grouped by template collection."""
        templates = connection.call(
            "list_question_templates", connection.client.list_question_templates
        )
        return project_mapping(
            filter_templates(config, templates),
            "Question templates, grouped by template collection",
            max_chars=config.total_char_budget,
        )

    def list_embedders() -> ToolResult:
        """Embedders with their vector size and input limit."""
        embedders = connection.call(
            "list_embedders", connection.client.embedders_info
        )
        return project_mapping(
            {"embedders": embedders},
            "Embedders behind the index (`max_model_length` is the ceiling of "
            "one chunk, in tokens)",
            max_chars=config.total_char_budget,
        )

    def list_rerankers() -> ToolResult:
        """Rerankers with their shared input limit."""
        rerankers = connection.call(
            "list_rerankers", connection.client.rerankers_info
        )
        return project_mapping(
            {"rerankers": rerankers},
            "Rerankers (`max_model_length` is shared by the query + text pair)",
            max_chars=config.total_char_budget,
        )

    return [
        ToolSpec(
            name="list_filter_options",
            title="List filter options",
            description=(
                "Metadata fields and values a search can filter by, limited "
                "to allowed collections when SSE_MCP_ALLOW_COLLECTIONS is "
                "set. Call it before building a filter so names match the "
                "server."
            ),
            fn=list_filter_options,
        ),
        ToolSpec(
            name="list_question_templates",
            title="List question templates",
            description=(
                "Allowed question templates of the organisation, grouped by "
                "template collection. Useful as ready-made questions for "
                "`search`."
            ),
            fn=list_question_templates,
        ),
        ToolSpec(
            name="list_embedders",
            title="List embedders",
            description=(
                "Embedders configured on the server, with `vector_size` and "
                "`max_model_length` — the largest single input, in tokens, "
                "of each of them."
            ),
            fn=list_embedders,
        ),
        ToolSpec(
            name="list_rerankers",
            title="List rerankers",
            description=(
                "Rerankers configured on the server with their input limit. "
                "The limit is shared by query and text, so a chunk fitting "
                "the embedder may still be truncated here."
            ),
            fn=list_rerankers,
        ),
    ]
