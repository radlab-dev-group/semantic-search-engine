"""
projection.py
-------------

``sse_lib`` models in, compact dicts and one readable text block out.

Every tool answers with ``structuredContent`` and text.  Both representations
are bounded independently by ``SSE_MCP_TOTAL_CHAR_BUDGET``; when the structured
payload has to be fitted, its renderer builds the text again from that exact
payload so the two never disagree about which hits survived.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Sequence

from sse_lib import (
    Answer,
    Collection,
    DocumentPreview,
    DocumentRef,
    SearchHistory,
    SearchResponse,
)

from .budget import compact_json, fit_payload
from .config import MCPConfig
from .document_cursor import DocumentCursor
from .errors import tool_error

DESCRIPTION_LIMIT = 300
SENTENCE_ENDS = ".!?…"
#: Reserve room for top-level fields around the list of search hits.
SEARCH_METADATA_BUDGET = 512
#: Sacrificial document metadata, in order, when a tiny total budget would
#: otherwise leave too little room for an exact text window and its cursors.
DOCUMENT_OPTIONAL_FIELDS = (
    "source_highlight",
    "highlight",
    "highlight_in_excerpt",
    "relative_path",
    "category",
    "chunks",
    "page_number",
    "use_in_search",
    "total_pages",
    "next_page",
    "chunk_type",
    "previous_cursor",
)

PayloadRenderer = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class ToolResult:
    """One tool answer: readable text plus the payload beside it."""

    text: str
    payload: dict[str, Any]
    renderer: PayloadRenderer | None = field(default=None, repr=False, compare=False)


# --- small helpers -----------------------------------------------------------
def dump(value: Any, *, indent: int | None = 2) -> str:
    """JSON of a payload, without escaping non-ASCII into ``\\uXXXX``."""
    return json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False)


def cut_text(text: str | None, limit: int) -> tuple[str, bool]:
    """``(text, truncated)``, cut at the last sentence end inside ``limit``."""
    raw = "" if text is None else str(text)
    if limit <= 0:
        return "", bool(raw)
    if len(raw) <= limit:
        return raw, False
    window = raw[: limit + 1]
    boundary = max(window.rfind(mark) for mark in SENTENCE_ENDS)
    if boundary >= limit // 2:
        return raw[: boundary + 1].rstrip(), True
    if limit == 1:
        return "…", True
    return raw[: limit - 1].rstrip() + "…", True


def slice_text(
    text: str | None, offset: int, limit: int
) -> tuple[str, int, int, bool]:
    """Return an exact raw window and the first not-yet-returned offset.

    Unlike a hit excerpt, a document window gets no display ellipsis and drops
    no whitespace: concatenating the ``text`` of each ``next_cursor`` therefore
    reconstructs the source character for character.
    """
    raw = "" if text is None else str(text)
    start = max(0, offset)
    if start > len(raw) or (raw and start == len(raw)):
        raise ValueError("the document cursor is past the end of the text")
    remaining = raw[start:]
    if len(remaining) <= limit:
        return remaining, start, len(raw), False
    window = remaining[: limit + 1]
    boundary = max(window.rfind(mark) for mark in SENTENCE_ENDS)
    consumed = boundary + 1 if boundary >= limit // 2 else limit
    next_offset = start + consumed
    return raw[start:next_offset], start, next_offset, True


def finalize_result(result: ToolResult, config: MCPConfig) -> ToolResult:
    """Enforce the hard budget of both MCP representations."""
    budget = config.total_char_budget
    payload, changed = fit_payload(result.payload, budget)
    if result.renderer is not None and (changed or len(result.text) > budget):
        try:
            text = result.renderer(payload)
        except (KeyError, IndexError, TypeError):
            # An extremely small budget may leave only continuation handles.
            text = f"Result fitted to the character budget:\n{compact_json(payload)}"
    else:
        text = result.text
    if len(text) > budget:
        marker = "\n… truncated"
        if budget > len(marker):
            text = cut_text(text, budget - len(marker))[0].rstrip() + marker
        else:
            text = cut_text(text, budget)[0]
    return ToolResult(text=text, payload=payload)


def _round(value: Any) -> float | int | None:
    """A finite score rounded to four decimals, or ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(number, 4) if math.isfinite(number) else None


def project_mapping(
    value: Any, heading: str, *, max_chars: int | None = None
) -> ToolResult:
    """A valid JSON line of a metadata endpoint, fitted with its heading."""
    raw = value if isinstance(value, dict) else {"value": value}
    if max_chars is None:
        payload = raw
    else:
        payload, _ = fit_payload(raw, max(2, max_chars - len(heading) - 1))
    text = f"{heading}\n{compact_json(payload)}"
    return ToolResult(
        text=text,
        payload=payload,
        renderer=lambda fitted: f"{heading}\n{compact_json(fitted)}",
    )


# --- collections and documents ----------------------------------------------
def project_collection(collection: Collection) -> dict[str, Any]:
    """One collection, as the model reads it."""
    description, _ = cut_text(collection.description, DESCRIPTION_LIMIT)
    return {
        "name": collection.name,
        "display_name": collection.display_name,
        "description": description,
        "document_count": collection.document_count_or_zero,
        "active_document_count": collection.active_document_count_or_zero,
        "default_generative_model": collection.default_generative_model,
        "can_edit": collection.can_edit,
        "sharing": {
            "scope": collection.sharing.scope,
            "shared_with_organisation": collection.sharing.shared_with_organisation,
            "permission": collection.sharing.permission,
        },
    }


def _render_collections(payload: dict[str, Any], filtered: bool) -> str:
    entries = payload.get("collections") or []
    total = payload.get("total", len(entries))
    lines = [
        (
            f"{len(entries)} of {total} collection(s) visible to this account"
            if len(entries) != total
            else f"{total} collection(s) visible to this account"
        )
    ]
    if filtered:
        lines[0] += " (filtered by SSE_MCP_ALLOW_COLLECTIONS)"
    for entry in entries:
        counts = f"{entry['document_count']} documents"
        if entry.get("active_document_count") is not None:
            counts += f", {entry['active_document_count']} active"
        label = entry.get("display_name") or entry["name"]
        lines.append(f"- {entry['name']} — {label} ({counts})")
        details = []
        if entry.get("default_generative_model"):
            details.append(f"model: {entry['default_generative_model']}")
        sharing = entry.get("sharing") or {}
        if sharing.get("scope") and sharing["scope"] != "private":
            details.append(
                f"sharing: {sharing['scope']} ({sharing.get('permission')})"
            )
        if details:
            lines.append(f"  {'; '.join(details)}")
        if entry.get("description"):
            lines.append(f"  {entry['description']}")
    if not entries:
        lines.append("  (none — the account sees no allowed collection yet)")
    if payload.get("budget_truncated"):
        lines.append("  … list truncated to the character budget")
    return "\n".join(lines)


def project_collections(
    collections: Sequence[Collection], config: MCPConfig
) -> ToolResult:
    """``list_collections``: what this account can search, and how much."""
    allowed = [item for item in collections if config.collection_allowed(item.name)]
    entries = [project_collection(item) for item in allowed]
    payload: dict[str, Any] = {
        "total": len(entries),
        "collections": entries,
        "hint": (
            "pass one of these `name` values as `collection`; a tool call "
            "without it uses SSE_MCP_DEFAULT_COLLECTION"
        ),
    }
    return ToolResult(
        text=_render_collections(payload, bool(config.allow_collections)),
        payload=payload,
        renderer=lambda value: _render_collections(
            value, bool(config.allow_collections)
        ),
    )


def _render_documents(payload: dict[str, Any]) -> str:
    entries = payload.get("documents") or []
    collection = payload.get("collection") or "?"
    total = payload.get("total", len(entries))
    excluded = sum(1 for entry in entries if entry.get("use_in_search") is False)
    lines = [f"{len(entries)} of {total} document(s) in `{collection}`"]
    if excluded:
        lines[0] += f" — {excluded} excluded from the search"
    for entry in entries[:200]:
        flag = (
            ""
            if entry.get("use_in_search") is not False
            else " [excluded from search]"
        )
        lines.append(f"- {entry['name']}{flag}")
    omitted = total - min(len(entries), 200)
    if omitted > 0:
        lines.append(f"  … {omitted} more document(s); narrow the budgeted list")
    if not entries:
        lines.append("  (none — the collection holds no indexed document)")
    return "\n".join(lines)


def project_documents(
    documents: Sequence[DocumentRef], collection: str
) -> ToolResult:
    """``list_documents``: the names of a collection, ids included."""
    entries = [
        {
            "name": document.name,
            "document_id": document.id,
            "use_in_search": document.use_in_search,
        }
        for document in documents
    ]
    payload: dict[str, Any] = {
        "collection": collection,
        "total": len(entries),
        "documents": entries,
        "hint": (
            "`document_id` addresses a document, `name` its file name; both "
            "are accepted by `get_document_content`"
        ),
    }
    return ToolResult(
        text=_render_documents(payload),
        payload=payload,
        renderer=_render_documents,
    )


def _render_categories(payload: dict[str, Any]) -> str:
    entries = payload.get("categories") or []
    total = payload.get("total", len(entries))
    lines = [
        f"{len(entries)} of {total} categorie(s) in "
        f"`{payload.get('collection') or '?'}`"
    ]
    lines.extend(f"- {entry}" for entry in entries)
    if not entries:
        lines.append("  (none — no document of this collection carries one)")
    elif len(entries) < total:
        lines.append("  … list truncated to the character budget")
    return "\n".join(lines)


def project_categories(categories: Iterable[str], collection: str) -> ToolResult:
    """``list_categories``: the categories used to scope a search."""
    entries = [str(entry) for entry in categories if str(entry or "").strip()]
    payload: dict[str, Any] = {
        "collection": collection,
        "total": len(entries),
        "categories": entries,
    }
    return ToolResult(
        text=_render_categories(payload),
        payload=payload,
        renderer=_render_categories,
    )


def _render_document_preview(payload: dict[str, Any]) -> str:
    start = payload.get("char_start") or 0
    end = payload.get("char_end", start)
    lines = [
        f"{payload.get('document_name') or 'document'} "
        f"(collection text, page {payload.get('from_page')}"
        + (f" of {payload['total_pages']}" if payload.get("total_pages") else "")
        + f", characters {start}–{end} of {payload.get('characters', 0)})"
    ]
    if payload.get("category"):
        lines[0] += f", category: {payload['category']}"
    lines.append("")
    lines.append(payload.get("text") or "(the document has no text in this window)")
    if payload.get("previous_cursor"):
        lines.extend(
            [
                "",
                "Earlier text — call `get_document_content` with only "
                f"`cursor=\"{payload['previous_cursor']}\"`.",
            ]
        )
    if payload.get("next_cursor"):
        lines.extend(
            [
                "",
                "Truncated — call `get_document_content` with only "
                f"`cursor=\"{payload['next_cursor']}\"` for the rest.",
            ]
        )
    elif payload.get("truncated") and not payload.get("next_cursor"):
        lines.extend(["", "Truncated to the character budget."])
    return "\n".join(lines)


def project_document_preview(
    preview: DocumentPreview,
    config: MCPConfig,
    *,
    collection: str = "",
    cursor: DocumentCursor | None = None,
    prefer_highlight: bool = False,
) -> ToolResult:
    """One losslessly continuable character window of a document."""
    raw = preview.content or ""
    limit = max(
        100,
        min(config.max_document_chars, config.total_char_budget // 2),
    )
    if cursor is None:
        if not collection:
            raise ValueError("collection is required to build document cursors")
        cursor = DocumentCursor(
            collection=collection,
            document_id=preview.document_id,
            document_name=preview.document_name,
            chunk_type=preview.chunk_type,
            from_page=preview.from_page,
            max_pages=max(1, len(preview.pages)),
        )
    offset = cursor.offset
    highlight = preview.highlight if isinstance(preview.highlight, dict) else None
    if prefer_highlight and highlight and len(raw) > limit:
        start = highlight.get("char_start")
        end = highlight.get("char_end")
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(raw)
            and end > limit
        ):
            offset = max(0, start - limit // 3)
            if end > offset + limit:
                offset = max(0, end - limit)

    try:
        _, start, _, _ = slice_text(raw, offset, limit)
    except ValueError as exc:
        raise tool_error(f"Invalid document `cursor`: {exc}") from exc
    previous = (
        replace(cursor, offset=max(0, start - limit)).encode() if start > 0 else None
    )
    dropped_fields: set[str] = set()

    def window(take: int, *, sentence_boundary: bool = False) -> ToolResult:
        """Build cursors *after* choosing the exact prefix which fits."""
        if sentence_boundary:
            excerpt, _, next_offset, cut = slice_text(raw, start, take)
        else:
            excerpt = raw[start : start + take]
            next_offset = start + len(excerpt)
            cut = next_offset < len(raw)
        following = None
        if next_offset < len(raw):
            following = replace(cursor, offset=next_offset).encode()
        elif preview.next_page:
            following = replace(
                cursor, from_page=int(preview.next_page), offset=0
            ).encode()

        projected_highlight = None
        highlight_in_excerpt = False
        if highlight:
            hs, he = highlight.get("char_start"), highlight.get("char_end")
            if (
                isinstance(hs, int)
                and isinstance(he, int)
                and start <= hs < he <= next_offset
            ):
                projected_highlight = {
                    **highlight,
                    "char_start": hs - start,
                    "char_end": he - start,
                }
                highlight_in_excerpt = True

        payload: dict[str, Any] = {
            "document_name": preview.document_name,
            "document_id": preview.document_id,
            "relative_path": preview.relative_path,
            "category": preview.category,
            "use_in_search": preview.use_in_search,
            "chunk_type": preview.chunk_type,
            "from_page": preview.from_page,
            "total_pages": preview.total_pages,
            "next_page": preview.next_page,
            "next_cursor": following,
            "previous_cursor": previous,
            "truncated": bool(cut or preview.truncated or following),
            "characters": len(raw),
            "char_start": start,
            "char_end": next_offset,
            "chunks": preview.chunks,
            "page_number": (preview.pages[0].page if preview.pages else None),
            "highlight": projected_highlight,
            "highlight_in_excerpt": highlight_in_excerpt,
            "text": excerpt,
        }
        if highlight and not highlight_in_excerpt:
            payload["source_highlight"] = highlight
        for key in dropped_fields:
            payload.pop(key, None)
        return ToolResult(
            text=_render_document_preview(payload),
            payload=payload,
            renderer=_render_document_preview,
        )

    def fits(candidate: ToolResult) -> bool:
        return (
            len(compact_json(candidate.payload)) <= config.total_char_budget
            and len(candidate.text) <= config.total_char_budget
        )

    def largest_exact_window(maximum: int) -> ToolResult | None:
        """Binary-search a raw prefix; never insert an ellipsis into it."""
        minimum = 0 if start == len(raw) else 1
        best: ToolResult | None = None
        while minimum <= maximum:
            middle = (minimum + maximum) // 2
            candidate = window(middle)
            if fits(candidate):
                best = candidate
                minimum = middle + 1
            else:
                maximum = middle - 1
        return best

    initial = window(limit, sentence_boundary=True)
    if fits(initial):
        return initial

    # The initial sentence-aware window does not fit.  Exact prefixes shorter
    # than it are monotonic in size, so find the largest one.  If metadata
    # leaves only a tiny window, sacrifice optional metadata before text.
    initial_size = len(initial.payload["text"])
    best = largest_exact_window(initial_size - 1)
    useful_size = min(256, initial_size)
    while best is None or len(best.payload["text"]) < useful_size:
        optional = next(
            (key for key in DOCUMENT_OPTIONAL_FIELDS if key not in dropped_fields),
            None,
        )
        if optional is None:
            break
        dropped_fields.add(optional)
        resized = window(initial_size)
        if fits(resized):
            return resized
        best = largest_exact_window(initial_size - 1)
    if best is not None:
        return best
    raise tool_error(
        "SSE_MCP_TOTAL_CHAR_BUDGET is too small for a lossless document "
        "window and its continuation cursor; increase it to at least 1000"
    )


# --- search ------------------------------------------------------------------
def project_hit(hit: Any) -> dict[str, Any]:
    """One hit, the fields a model reasons with (no left/right context)."""
    return {
        "score": _round(hit.score),
        "score_normalized": _round(hit.score_normalized),
        "similarity": _round(hit.similarity),
        "document_name": hit.document_label or hit.document_name,
        "page_number": hit.page_number,
        "text_number": hit.text_number,
        "text_id": hit.text_id,
        "document_id": hit.document_id,
        "char_start": hit.char_start,
        "char_end": hit.char_end,
        "collection_name": hit.collection_name or None,
        "collection_label": hit.collection_label or None,
        "has_context": bool(hit.left_context or hit.right_context),
    }


def _within_budget(hits: list[Any], config: MCPConfig) -> tuple[list[dict], int]:
    """Fit hit JSON, cutting even the first hit to the remaining budget."""
    entries: list[dict] = []
    used = 0
    dropped = 0
    budget = max(64, config.total_char_budget - SEARCH_METADATA_BUDGET)
    for hit in hits:
        remaining = budget - used
        if remaining < 64:
            dropped += 1
            continue
        text_limit = max(32, min(config.max_chars_per_hit, remaining // 2))
        text, truncated = cut_text(hit.text, text_limit)
        entry = project_hit(hit)
        entry["text"] = text
        entry["truncated"] = truncated
        size = len(compact_json(entry))
        if size > remaining:
            excess = size - remaining
            new_limit = len(text) - excess - 8
            if new_limit < 32:
                dropped += 1
                continue
            entry["text"], entry["truncated"] = cut_text(hit.text, new_limit)
            size = len(compact_json(entry))
        if size > remaining:
            dropped += 1
            continue
        used += size
        entries.append(entry)
    return entries, dropped


def _render_search(payload: dict[str, Any]) -> str:
    scope = payload.get("collection")
    display = (
        scope
        if isinstance(scope, str)
        else ", ".join(str(item) for item in scope or [])
    )
    total = payload.get("total", 0)
    query_id = payload.get("query_response_id")
    lines = [f"{total} hit(s) for {payload.get('query')!r} in `{display}`"]
    if query_id is not None:
        lines[0] += f" (query_response_id={query_id})"
    if payload.get("collection_names"):
        lines[0] += f" — collections: {', '.join(payload['collection_names'])}"
    lines.append("")
    multi = len(payload.get("collection_names") or []) > 1
    for index, entry in enumerate(payload.get("hits") or [], start=1):
        where = entry.get("document_name") or "document"
        if entry.get("page_number") is not None:
            where += f", p.{entry['page_number']}"
        if multi and entry.get("collection_label"):
            where += f" [{entry['collection_label']}]"
        if entry.get("score") is not None:
            where += f", score {entry['score']}"
        if entry.get("collection_name"):
            where += f" (collection `{entry['collection_name']}`)"
        lines.append(f"[{index}] {where}")
        lines.append(entry.get("text") or "(no text)")
        lines.append("")
    dropped = payload.get("dropped_hits") or 0
    if dropped:
        lines.append(
            f"Dropped {dropped} hit(s) to stay under the character budget — "
            "read the stored search with `get_search` and `hit_offset`, or "
            "narrow the query."
        )
    if query_id is not None:
        lines.append(
            f"Keep `query_response_id` {query_id} to ask `generate_answer` "
            "about these hits."
        )
    if not payload.get("hits"):
        lines.append(
            "No hit — try a broader query, `hybrid_search=true`, a lower "
            "`min_similarity`, or another collection."
        )
    return "\n".join(lines).rstrip()


def project_search(
    response: SearchResponse, config: MCPConfig, scope: str | list[str]
) -> ToolResult:
    """``search``: hits under a character budget, plus the stored query id."""
    hits = list(response.hits)
    entries, dropped = _within_budget(hits, config)
    total = len(hits)
    truncated = bool(dropped) or any(entry["truncated"] for entry in entries)
    scope_value: str | list[str] = scope if isinstance(scope, str) else list(scope)
    payload: dict[str, Any] = {
        "query": response.query,
        "query_response_id": response.query_response_id,
        "collection": scope_value,
        "collection_names": response.collection_names,
        "multi_collection_mode": response.multi_collection_mode,
        "total": total,
        "returned": len(entries),
        "dropped_hits": dropped,
        "truncated": truncated,
        "hits": entries,
    }
    if config.verbose:
        payload["stats"] = response.stats
        payload["template_prompts"] = response.template_prompts
    return ToolResult(
        text=_render_search(payload), payload=payload, renderer=_render_search
    )


def project_rewritten_query(rewritten: str, original: str) -> ToolResult:
    """``rewrite_query``: the standalone retrieval query."""
    text = f"Rewritten query:\n{rewritten}"
    if rewritten.strip() != original.strip():
        text += f"\n(original: {original!r})"
    return ToolResult(
        text=text,
        payload={"rewritten_query": rewritten, "original_query": original},
    )


def _render_answer(payload: dict[str, Any]) -> str:
    lines = ["Answer:", payload.get("answer") or "(the model returned no text)"]
    if payload.get("answer_translated"):
        lines.extend(["", "Translated answer:", payload["answer_translated"]])
    citations = payload.get("citations") or []
    if citations:
        lines.extend(["", f"{len(citations)} citation(s):"])
        lines.extend(f"- {entry}" for entry in citations[:20])
    if payload.get("generation_time") is not None:
        lines.append(f"(generated in {payload['generation_time']:.1f}s)")
    return "\n".join(lines)


def project_answer(
    answer: Answer, query_response_id: int, config: MCPConfig | None = None
) -> ToolResult:
    """``generate_answer``: the answer and the sources it quotes."""
    limit = config.max_document_chars if config is not None else 100000
    citations = [
        {
            key: entry.get(key)
            for key in (
                "document_name",
                "document",
                "page",
                "text_id",
                "document_id",
                "collection_name",
                "text",
                "score",
            )
            if isinstance(entry, dict) and key in entry
        }
        for entry in answer.citations
        if isinstance(entry, dict)
    ]
    answer_text, truncated = cut_text(answer.answer, limit)
    payload: dict[str, Any] = {
        "response_id": answer.response_id,
        "query_response_id": query_response_id,
        "answer": answer_text,
        "answer_translated": (
            cut_text(answer.answer_translated, limit)[0]
            if answer.answer_translated
            else None
        ),
        "generation_time": answer.generation_time,
        "citations": citations,
        "truncated": truncated,
    }
    return ToolResult(
        text=_render_answer(payload), payload=payload, renderer=_render_answer
    )


# --- history -----------------------------------------------------------------
def project_history_entry(
    entry: SearchHistory,
    config: MCPConfig,
    *,
    hit_offset: int = 0,
    hit_limit: int | None = None,
) -> dict[str, Any]:
    """One stored search, with a bounded, pageable window of its hits."""
    answers = [
        {
            "response_id": answer.response_id,
            "is_generative": answer.is_generative,
            "generated_answer": cut_text(
                answer.generated_answer, config.max_document_chars
            )[0],
            "rate_value": answer.rate_value,
            "rate_comment": answer.rate_comment,
            "generation_time": answer.generation_time,
        }
        for answer in entry.answers
    ]
    all_hits = SearchResponse(
        query=entry.query,
        query_response_id=entry.query_response_id,
        results=entry.results,
        detailed_results=entry.detailed_results,
    ).hits
    limit = config.cap_results(hit_limit)
    start = max(0, hit_offset)
    hits = []
    for hit in all_hits[start : start + limit]:
        projected = project_hit(hit)
        projected["text"], projected["truncated"] = cut_text(
            hit.text, config.max_chars_per_hit
        )
        hits.append(projected)
    next_offset = start + len(hits) if start + len(hits) < len(all_hits) else None
    from .tools.scope import history_collection_names  # avoid registry cycle

    scope = history_collection_names(entry)
    return {
        "query_id": entry.query_id,
        "query_response_id": entry.query_response_id,
        "query": entry.query,
        "created_on": entry.created_on,
        "collection_name": entry.collection_name,
        "collection_names": scope,
        "query_options": entry.query_options,
        "total_hits": len(all_hits),
        "hit_offset": start,
        "returned_hits": len(hits),
        "next_hit_offset": next_offset,
        "hits": hits,
        "answers": answers,
    }


def _render_history(payload: dict[str, Any]) -> str:
    projected = payload.get("history") or []
    reported = payload.get("reported", len(projected))
    lines = [f"{len(projected)} stored search(es)"]
    if reported > len(projected):
        lines[0] += f" of {reported}"
    for entry in projected:
        when = f" ({entry['created_on']})" if entry.get("created_on") else ""
        scope = ", ".join(entry.get("collection_names") or []) or "?"
        lines.append(
            f"- [{entry['query_response_id']}] {entry['query']!r}"
            f" in `{scope}`{when}"
        )
    if not projected:
        lines.append("  (none — this account has no allowed searches yet)")
    elif payload.get("next_offset") is not None:
        remaining = max(
            0, reported - int(payload.get("offset") or 0) - len(projected)
        )
        lines.append(
            f"  … {remaining} more allowed entries; call "
            f"`list_search_history` with `offset={payload['next_offset']}`"
        )
    return "\n".join(lines)


def project_history(
    entries: Sequence[SearchHistory],
    config: MCPConfig,
    limit: int | None = None,
    *,
    offset: int = 0,
) -> ToolResult:
    """``list_search_history``: recent allowed searches of this account."""
    from .tools.scope import history_allowed  # local import avoids a module cycle

    allowed = [entry for entry in entries if history_allowed(config, entry)]
    cap = config.max_history_entries
    if limit is not None:
        cap = max(1, min(int(limit), cap))
    start = max(0, offset)
    kept = allowed[start : start + cap]
    projected = [project_history_entry(entry, config) for entry in kept]
    next_offset = start + len(kept) if start + len(kept) < len(allowed) else None
    payload: dict[str, Any] = {
        "total": len(projected),
        "reported": len(allowed),
        "offset": start,
        "next_offset": next_offset,
        "history": projected,
    }
    return ToolResult(
        text=_render_history(payload), payload=payload, renderer=_render_history
    )


def _render_search_detail(payload: dict[str, Any]) -> str:
    scope = ", ".join(payload.get("collection_names") or []) or "?"
    lines = [f"[{payload['query_response_id']}] {payload['query']!r} in `{scope}`"]
    if payload.get("created_on"):
        lines[0] += f" ({payload['created_on']})"
    lines.append(
        f"{payload.get('total_hits', 0)} hit(s), "
        f"{len(payload.get('answers') or [])} answer(s); "
        f"showing {payload.get('returned_hits', 0)} hit(s) from "
        f"offset {payload.get('hit_offset', 0)}"
    )
    for answer in payload.get("answers") or []:
        text = answer.get("generated_answer") or ""
        if text:
            lines.extend(["", "Answer:", text])
    if payload.get("next_hit_offset") is not None:
        lines.extend(
            [
                "",
                "More hits — call `get_search` with the same "
                "`query_response_id` and "
                f"`hit_offset={payload['next_hit_offset']}`.",
            ]
        )
    return "\n".join(lines)


def project_search_detail(
    entry: SearchHistory,
    config: MCPConfig,
    *,
    hit_offset: int = 0,
    hit_limit: int | None = None,
) -> ToolResult:
    """``get_search``: one stored search with a page of hits and its answers."""
    projected = project_history_entry(
        entry, config, hit_offset=hit_offset, hit_limit=hit_limit
    )
    return ToolResult(
        text=_render_search_detail(projected),
        payload=projected,
        renderer=_render_search_detail,
    )
