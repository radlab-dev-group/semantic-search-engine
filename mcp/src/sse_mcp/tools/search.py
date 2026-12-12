"""
tools/search.py
---------------

Hybrid search (which persists a history row) and conversational query rewrite
(which invokes an LLM but stores neither a search nor a chat).

Question-language detection is enabled by default: current engines use it for
PostgreSQL FTS stemming/stop words only, not to filter out chunks in another
language.  ``SSE_MCP_IGNORE_QUESTION_LANG_DETECT=true`` remains an escape hatch
for older engines.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict
from sse_lib.options import DEFAULT_MULTI_COLLECTION_MODE

from ..client import ConnectionLike
from ..config import MCPConfig
from ..errors import tool_error
from ..projection import ToolResult, project_rewritten_query, project_search
from .scope import resolve_collection, resolve_collections
from .spec import ToolSpec

MAX_REWRITE_TURNS = 12
MAX_REWRITE_TURN_CHARS = 4000
MAX_REWRITE_HISTORY_CHARS = 16000


class ConversationTurn(BaseModel):
    """One chronological user question and assistant answer, nothing else."""

    model_config = ConfigDict(extra="forbid", strict=True)

    user: str
    assistant: str


def _bounded_history(
    turns: list[ConversationTurn] | None,
) -> list[dict[str, str]]:
    entries = turns or []
    if len(entries) > MAX_REWRITE_TURNS:
        raise tool_error(
            f"`historical_messages` accepts at most {MAX_REWRITE_TURNS} "
            "recent turns; pass the most recent ones"
        )
    bounded: list[dict[str, str]] = []
    total = 0
    for index, turn in enumerate(entries, start=1):
        if not isinstance(turn, ConversationTurn):  # direct, non-SDK caller
            raise tool_error(
                f"history turn {index} must contain exactly `user` and `assistant`"
            )
        user, assistant = turn.user.strip(), turn.assistant.strip()
        if not user or not assistant:
            raise tool_error(f"history turn {index} cannot contain empty text")
        if (
            len(user) > MAX_REWRITE_TURN_CHARS
            or len(assistant) > MAX_REWRITE_TURN_CHARS
        ):
            raise tool_error(
                f"history turn {index} exceeds {MAX_REWRITE_TURN_CHARS} "
                "characters per message"
            )
        total += len(user) + len(assistant)
        bounded.append({"user": user, "assistant": assistant})
    if total > MAX_REWRITE_HISTORY_CHARS:
        raise tool_error(
            f"`historical_messages` exceeds {MAX_REWRITE_HISTORY_CHARS} "
            "characters in total; keep only the relevant recent turns"
        )
    return bounded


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
    if min_similarity is not None and not 0.0 <= min_similarity <= 1.0:
        raise tool_error("`min_similarity` must be between 0 and 1")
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


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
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
        if collection and collections:
            raise tool_error("pass either `collection` or `collections`, not both")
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
                    names[0],
                    query,
                    options,
                    collection_names=names,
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

    def rewrite_query(
        query: str,
        generative_model: str | None = None,
        historical_messages: list[ConversationTurn] | None = None,
    ) -> ToolResult:
        """A follow-up question plus optional chat turns, made standalone."""
        model = str(generative_model or "").strip()
        model = model or config.default_generative_model
        if not model:
            raise tool_error(
                "`generative_model` is required: pass one from "
                "`list_generative_models()`, or set "
                "SSE_MCP_DEFAULT_GENERATIVE_MODEL"
            )
        history = _bounded_history(historical_messages)
        rewritten = connection.call(
            "rewrite_query",
            lambda: connection.client.rewrite_query(
                query,
                generative_model=model,
                historical_messages=history,
            ),
        )
        return project_rewritten_query(rewritten, query)

    return [
        ToolSpec(
            name="search",
            title="Search",
            description=(
                "Hybrid (dense + lexical) search of one collection, or several "
                "with `collections`. Every requested collection must be "
                "allowed. Scope with `categories`, `documents`, `keywords`; "
                "`lexical_only=true` uses full-text search with question "
                "language stemming. This stores a history row. Keep "
                "`query_response_id` for `generate_answer` and `get_search`; "
                "each hit includes its technical `collection_name` for "
                "`get_document_content`."
            ),
            fn=search,
            read_only=False,
            idempotent=False,
            destructive=False,
        ),
        ToolSpec(
            name="rewrite_query",
            title="Rewrite a query",
            description=(
                "Turns a follow-up question into a standalone retrieval query "
                "with a generative model. For pronouns or references, pass "
                "chronological `historical_messages` as `{user, assistant}` "
                f"turns (at most {MAX_REWRITE_TURNS} recent turns). It does "
                "not search documents or store a chat."
            ),
            fn=rewrite_query,
            idempotent=False,
        ),
    ]
