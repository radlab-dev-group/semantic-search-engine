"""
tools/generation.py
-------------------

A RAG answer over a stored search, and the models it can be asked with.

``generative_answer`` validates its options against the collection's
``generation_options``, so ``generative_model`` and ``percentage_rank_mass``
are mandatory there — a missing one is serialised without the key and refused.
Both are therefore filled in here: the argument, else
``SSE_MCP_DEFAULT_GENERATIVE_MODEL``, else the default of the collection the
stored search ran in.
"""

from __future__ import annotations

import logging
from typing import Any

from ..client import SSEConnection
from ..config import MCPConfig
from ..errors import tool_error
from ..projection import ToolResult, project_answer, project_mapping
from .spec import ToolSpec

logger = logging.getLogger("sse_mcp")


def _resolve_model(
    config: MCPConfig,
    connection: SSEConnection,
    query_response_id: int,
    requested: str | None,
) -> str:
    """The model to generate with: argument, environment, collection default."""
    model = str(requested or "").strip() or config.default_generative_model
    if model:
        return model
    collection = None
    try:
        collection = connection.collection_of(query_response_id)
    except Exception as exc:  # noqa: BLE001 - the default is a convenience
        logger.debug(
            "no collection default for query_response_id=%s: %s",
            query_response_id,
            exc,
        )
    if collection is not None and collection.default_generative_model:
        return collection.default_generative_model
    raise tool_error(
        "`generative_model` is required: pass one from `list_generative_models`,"
        " or set SSE_MCP_DEFAULT_GENERATIVE_MODEL"
    )


def build(config: MCPConfig, connection: SSEConnection) -> list[ToolSpec]:
    """Answer generation and the list of models."""

    def generate_answer(
        query_response_id: int,
        generative_model: str | None = None,
        percentage_rank_mass: float | None = None,
        query_instruction: str | None = None,
        system_prompt: str | None = None,
        answer_language: str | None = None,
        translate_answer: bool | None = None,
    ) -> ToolResult:
        """A RAG answer with numbered citations."""
        model = _resolve_model(
            config, connection, query_response_id, generative_model
        )
        options: dict[str, Any] = {
            "generative_model": model,
            "percentage_rank_mass": (
                config.percentage_rank_mass
                if percentage_rank_mass is None
                else percentage_rank_mass
            ),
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
        )
        return project_answer(answer, query_response_id)

    def list_generative_models() -> ToolResult:
        """The generative models the deployment offers."""
        models = connection.call(
            "list_generative_models", connection.client.list_generative_models
        )
        return project_mapping(models, "Generative models configured on the server")

    return [
        ToolSpec(
            name="generate_answer",
            title="Generate an answer",
            description=(
                "Answers a question from the hits of a stored search. Takes "
                "`query_response_id` of `search` — not the query text. The "
                "answer quotes its sources by number; read them back with "
                "`get_document_content`. Read-only with respect to the corpus, "
                "but it stores the answer next to that search."
            ),
            fn=generate_answer,
            idempotent=False,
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
