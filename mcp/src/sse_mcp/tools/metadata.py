"""
tools/metadata.py
-----------------

What the deployment is configured with: the metadata a search can be filtered
by, the question templates of an organisation, and the embedders and rerankers
behind the index.

These four answers are the deployment's own configuration, not the corpus, so
they go out as the JSON the API returned — cut to the character budget like
every other answer.
"""

from __future__ import annotations

from ..client import SSEConnection
from ..config import MCPConfig
from ..projection import ToolResult, project_mapping
from .spec import ToolSpec


def build(config: MCPConfig, connection: SSEConnection) -> list[ToolSpec]:
    """The configuration reads of the server."""

    def list_filter_options() -> ToolResult:
        """Metadata used to build filter drop-downs."""
        options = connection.call(
            "list_filter_options", connection.client.list_filter_options
        )
        return project_mapping(
            options,
            "Metadata fields a search can be filtered by",
            max_chars=config.total_char_budget,
        )

    def list_question_templates() -> ToolResult:
        """Question templates grouped by their collection."""
        templates = connection.call(
            "list_question_templates", connection.client.list_question_templates
        )
        return project_mapping(
            templates,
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
        )

    def list_rerankers() -> ToolResult:
        """Rerankers with their shared input limit."""
        rerankers = connection.call(
            "list_rerankers", connection.client.rerankers_info
        )
        return project_mapping(
            {"rerankers": rerankers},
            "Rerankers (`max_model_length` is shared by the query + text pair)",
        )

    return [
        ToolSpec(
            name="list_filter_options",
            title="List filter options",
            description=(
                "The metadata fields and their values which a deployment "
                "indexes, i.e. what a search can be filtered by. Call it before "
                "building a filter, so the field and value names are the ones "
                "the server knows."
            ),
            fn=list_filter_options,
        ),
        ToolSpec(
            name="list_question_templates",
            title="List question templates",
            description=(
                "Question templates of the organisation, grouped by the "
                "template collection they belong to. Useful as ready-made "
                "questions for `search`."
            ),
            fn=list_question_templates,
        ),
        ToolSpec(
            name="list_embedders",
            title="List embedders",
            description=(
                "Embedders configured on the server, with `vector_size` and "
                "`max_model_length` — the largest single input, in tokens, of "
                "each of them."
            ),
            fn=list_embedders,
        ),
        ToolSpec(
            name="list_rerankers",
            title="List rerankers",
            description=(
                "Rerankers configured on the server with their input limit. "
                "The limit is shared by the query and the text pair, so a "
                "chunk which fits the embedder may still be truncated here."
            ),
            fn=list_rerankers,
        ),
    ]
