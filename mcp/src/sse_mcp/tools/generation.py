"""
tools/generation.py
-------------------

RAG answer generation over an allowed stored search, plus model discovery.
Generation persists an answer next to the query, so its MCP annotations say it
is a non-destructive, non-idempotent write.
"""

from __future__ import annotations

import logging
from typing import Any

from sse_lib import Collection, SearchHistory

from ..client import ConnectionLike
from ..config import MCPConfig
from ..errors import tool_error
from ..projection import ToolResult, project_answer, project_mapping
from .scope import require_history_allowed
from .spec import ToolSpec

logger = logging.getLogger("sse_mcp")


def _resolve_model(
    config: MCPConfig,
    connection: ConnectionLike,
    entry: SearchHistory,
    requested: str | None,
) -> str:
    model = str(requested or "").strip() or config.default_generative_model
    if model:
        return model
    collection: Collection | None = None
    if entry.collection_name and config.collection_allowed(entry.collection_name):
        try:
            collection = connection.call(
                "get_collection",
                lambda: connection.client.get_collection(
                    entry.collection_name or ""
                ),
                collection=entry.collection_name,
            )
        except Exception as exc:  # noqa: BLE001 - default is a convenience
            logger.debug("no collection default for stored search: %s", exc)
    if collection is not None and collection.default_generative_model:
        return collection.default_generative_model
    raise tool_error(
        "`generative_model` is required: pass one from `list_generative_models`,"
        " or set SSE_MCP_DEFAULT_GENERATIVE_MODEL"
    )


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
    def generate_answer(
        query_response_id: int,
        generative_model: str | None = None,
        percentage_rank_mass: float | None = None,
        query_instruction: str | None = None,
        system_prompt: str | None = None,
        answer_language: str | None = None,
        translate_answer: bool | None = None,
    ) -> ToolResult:
        """A RAG answer with numbered citations, persisted in the history."""
        if isinstance(query_response_id, bool) or query_response_id < 1:
            raise tool_error("`query_response_id` must be a positive integer")
        entry = connection.call(
            "get_search",
            lambda: connection.client.get_search_history(query_response_id),
        )
        # Check before invoking an LLM or persisting an answer.  This covers
        # every collection of a legacy multi-collection query as well.
        require_history_allowed(config, entry)
        model = _resolve_model(config, connection, entry, generative_model)
        rank_mass = (
            config.percentage_rank_mass
            if percentage_rank_mass is None
            else percentage_rank_mass
        )
        if not 0.0 <= rank_mass <= 100.0:
            raise tool_error("`percentage_rank_mass` must be between 0 and 100")
        options: dict[str, Any] = {
            "generative_model": model,
            "percentage_rank_mass": rank_mass,
        }
        if answer_language:
            options["answer_language"] = answer_language
        if translate_answer is not None:
            options["translate_answer"] = translate_answer
        answer = connection.call(
            "generate_answer",
            lambda: connection.client.generative_answer_with_citations(
                query_response_id,
                query_instruction=query_instruction or "",
                system_prompt=system_prompt,
                **options,
            ),
            collection=entry.collection_name,
        )
        return project_answer(answer, query_response_id, config)

    def list_generative_models() -> ToolResult:
        """The generative models the deployment offers."""
        models = connection.call(
            "list_generative_models", connection.client.list_generative_models
        )
        return project_mapping(
            models,
            "Generative models configured on the server",
            max_chars=config.total_char_budget,
        )

    return [
        ToolSpec(
            name="generate_answer",
            title="Generate an answer",
            description=(
                "Answers from the hits of an allowed stored search. Takes "
                "`query_response_id` of `search`, not query text. The answer "
                "quotes numbered sources and is persisted beside that search; "
                "it does not modify the document index."
            ),
            fn=generate_answer,
            read_only=False,
            idempotent=False,
            destructive=False,
        ),
        ToolSpec(
            name="list_generative_models",
            title="List generative models",
            description=(
                "Active generative models of the deployment. Their names are "
                "what `generate_answer` and `rewrite_query` take as "
                "`generative_model`."
            ),
            fn=list_generative_models,
        ),
    ]
