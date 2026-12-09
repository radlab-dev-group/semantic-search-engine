"""
tools/search.py
---------------

The two tools which produce text: the search itself and the rewrite of a
question into a retrieval query.

The tuning knobs stay server side on purpose — ``dense_weight``,
``lexical_weight``, ``rrf_k``, ``metadata_filter_groups`` and
``max_chunks_per_document`` are merged in from the collection's
``default_search_options`` — so only the options below are exposed.  The
search answers with the ``query_response_id`` of the stored query, which is
the handle ``generate_answer`` takes.

A search carries no language of its own: the engine detects the language of
the question and would scope both legs by it — chunks of another language
drop out, and a database without a ``polish`` text search configuration
answers the lexical leg with a 500.  ``SSE_MCP_IGNORE_QUESTION_LANG_DETECT``
(on by default) asks it to leave the language alone.
"""

from __future__ import annotations

from typing import Any

from sse_lib.options import DEFAULT_MULTI_COLLECTION_MODE

from ..client import SSEConnection
from ..config import MCPConfig
from ..errors import tool_error
from ..projection import ToolResult, project_rewritten_query, project_search
from .scope import resolve_collection, resolve_collections
from .spec import ToolSpec


def _options(
    config: MCPConfig,
    max_results: int | None,
    categories: list[str] | None,
    documents: list[str] | None,
    keywords: list[str] | None,
    keywords_match: str | None,
    hybrid_search: bool | None,
    lexical_only: bool | None,
    min_similarity: float | None,
    rerank_results: bool | None,
) -> dict[str, Any]:
    """The options of one search, ``None`` and empty lists dropped.

    A ``None`` would overwrite the collection default with nothing, so only
    the values the caller actually set are sent.
    """
    candidates: dict[str, Any] = {
        "max_results": config.cap_results(max_results),
        "categories": categories,
        "documents": documents,
        "keywords": keywords,
        "keywords_match": keywords_match,
        "hybrid_search": hybrid_search,
        "lexical_only": lexical_only,
        "min_similarity": min_similarity,
        "rerank_results": rerank_results,
    }
    return {
        key: value
        for key, value in candidates.items()
        if value is not None and value != []
    }


def build(config: MCPConfig, connection: SSEConnection) -> list[ToolSpec]:
    """The search and the query rewrite."""

    def search(
        query: str,
        collection: str | None = None,
        collections: list[str] | None = None,
        multi_collection_mode: str | None = None,
        max_results: int | None = None,
        categories: list[str] | None = None,
        documents: list[str] | None = None,
        keywords: list[str] | None = None,
        keywords_match: str | None = None,
        hybrid_search: bool | None = None,
        lexical_only: bool | None = None,
        min_similarity: float | None = None,
        rerank_results: bool | None = None,
    ) -> ToolResult:
        """Hybrid search over one collection or over several."""
        options = _options(
            config,
            max_results,
            categories,
            documents,
            keywords,
            keywords_match,
            hybrid_search,
            lexical_only,
            min_similarity,
            rerank_results,
        )
        if collections:
            names = resolve_collections(config, collections)
            mode = multi_collection_mode or DEFAULT_MULTI_COLLECTION_MODE
            response = connection.call(
                "search",
                lambda: connection.client.search(
                    names,
                    query,
                    options,
                    multi_collection_mode=mode,
                    ignore_question_lang_detect=config.ignore_question_lang_detect,
                ),
                collection=names[0],
            )
            scope: str | list[str] = names if len(names) > 1 else names[0]
        else:
            name = resolve_collection(config, collection)
            response = connection.call(
                "search",
                lambda: connection.client.search(
                    name,
                    query,
                    options,
                    ignore_question_lang_detect=config.ignore_question_lang_detect,
                ),
                collection=name,
            )
            scope = name
        return project_search(response, config, scope)

    def rewrite_query(query: str, generative_model: str | None = None) -> ToolResult:
        """A question turned into a standalone retrieval query."""
        model = str(generative_model or "").strip()
        model = model or config.default_generative_model
        if not model:
            raise tool_error(
                "`generative_model` is required: pass one from "
                "`list_generative_models()`, or set "
                "SSE_MCP_DEFAULT_GENERATIVE_MODEL"
            )
        rewritten = connection.call(
            "rewrite_query",
            lambda: connection.client.rewrite_query(query, generative_model=model),
        )
        return project_rewritten_query(rewritten, query)

    return [
        ToolSpec(
            name="search",
            title="Search",
            description=(
                "Hybrid (dense + lexical) search of one collection, or of "
                "several with `collections`. `collection` falls back to "
                "SSE_MCP_DEFAULT_COLLECTION. Scope with `categories`, "
                "`documents`, `keywords`; `lexical_only=true` answers from the "
                "full-text leg alone. Read-only with respect to the corpus — "
                "it stores the query in the search history. The answer carries "
                "`query_response_id`: keep it to ask `generate_answer` about "
                "these hits, and `get_document_content` with a hit's `text_id` "
                "to read more around one of them."
            ),
            fn=search,
        ),
        ToolSpec(
            name="rewrite_query",
            title="Rewrite a query",
            description=(
                "Turns a follow-up question into a standalone retrieval query "
                "with a generative model. Call it before `search` when the "
                'question refers to earlier turns ("and its salary?"). It '
                "does not search and stores no chat."
            ),
            fn=rewrite_query,
            idempotent=False,
        ),
    ]
