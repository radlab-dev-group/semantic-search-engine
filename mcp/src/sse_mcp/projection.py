"""
projection.py
-------------

``sse_lib`` models in, compact dicts and one text block out.

Every tool answers with two things: a payload a client can act on
(``structuredContent``) and text for a client which only shows text.  The raw
body of ``search_with_options`` carries ``text_str`` plus ``left_context`` and
``right_context`` per hit and duplicates most of it in ``structured_results``,
so one call would cost 10-40k tokens.  What stays: the fields of a hit the
model needs, the text cut at a sentence boundary, and a budget which drops
hits from the tail and says how many went.

Everything here is pure — no client, no SDK, no network — which is what makes
the token budget testable against a canned body.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from sse_lib import (
    Answer,
    Collection,
    DocumentPreview,
    DocumentRef,
    SearchHistory,
    SearchResponse,
)

from .config import MCPConfig

#: A collection description is a blurb, not a payload.
DESCRIPTION_LIMIT = 300
SENTENCE_ENDS = ".!?…"


@dataclass(frozen=True)
class ToolResult:
    """One tool answer: readable text plus the payload beside it."""

    text: str
    payload: dict[str, Any]


# --- small helpers -----------------------------------------------------------
def dump(value: Any, *, indent: int | None = 2) -> str:
    """JSON of a payload, without escaping non-ASCII into ``\\uXXXX``."""
    return json.dumps(value, ensure_ascii=False, indent=indent)


def cut_text(text: str | None, limit: int) -> tuple[str, bool]:
    """``(text, truncated)``, cut at the last sentence end inside ``limit``."""
    raw = "" if text is None else str(text)
    if limit <= 0:
        return "", bool(raw)
    if len(raw) <= limit:
        return raw, False
    window = raw[: limit + 1]
    boundary = max(window.rfind(mark) for mark in SENTENCE_ENDS)
    # A sentence end in the first half of the window would throw away more
    # than half of the budget, so the hard cut wins there.
    if boundary >= limit // 2:
        return raw[: boundary + 1].rstrip(), True
    # One character is left for the marker, so the result never exceeds `limit`.
    return raw[: limit - 1].rstrip() + "…", True


def _round(value: Any) -> float | int | None:
    """A score as a number with four decimals, or ``None``."""
    if value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def project_mapping(
    value: Any, heading: str, *, max_chars: int | None = None
) -> ToolResult:
    """A JSON answer of the metadata endpoints (filters, templates, models)."""
    payload = value if isinstance(value, dict) else {"value": value}
    text = dump(payload)
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n… truncated"
    return ToolResult(text=f"{heading}\n{text}", payload=payload)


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


def project_collections(
    collections: Sequence[Collection], config: MCPConfig
) -> ToolResult:
    """``list_collections``: what this account can search, and how much."""
    allowed = [item for item in collections if config.collection_allowed(item.name)]
    entries = [project_collection(item) for item in allowed]
    lines = [
        f"{len(entries)} collection(s) visible to this account"
        + (
            " (filtered by SSE_MCP_ALLOW_COLLECTIONS)"
            if config.allow_collections
            else ""
        )
    ]
    for entry in entries:
        counts = f"{entry['document_count']} documents"
        if entry["active_document_count"] is not None:
            counts += f", {entry['active_document_count']} active"
        label = entry["display_name"] or entry["name"]
        lines.append(f"- {entry['name']} — {label} ({counts})")
        details = []
        if entry["default_generative_model"]:
            details.append(f"model: {entry['default_generative_model']}")
        sharing = entry["sharing"]
        if sharing["scope"] and sharing["scope"] != "private":
            details.append(f"sharing: {sharing['scope']} ({sharing['permission']})")
        if details:
            lines.append(f"  {'; '.join(details)}")
        if entry["description"]:
            lines.append(f"  {entry['description']}")
    if not entries:
        lines.append("  (none — the account sees no collection yet)")
    payload = {
        "total": len(entries),
        "collections": entries,
        "hint": (
            "pass one of these `name` values as `collection`; a tool call "
            "without it uses SSE_MCP_DEFAULT_COLLECTION"
        ),
    }
    return ToolResult(text="\n".join(lines), payload=payload)


def project_documents(
    documents: Sequence[DocumentRef],
    collection: str,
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
    excluded = sum(1 for entry in entries if entry["use_in_search"] is False)
    lines = [f"{len(entries)} document(s) in `{collection}`"]
    if excluded:
        lines[0] += f" — {excluded} excluded from the search"
    for entry in entries[:200]:
        flag = (
            "" if entry["use_in_search"] is not False else " [excluded from search]"
        )
        lines.append(f"- {entry['name']}{flag}")
    if len(entries) > 200:
        lines.append(f"  … {len(entries) - 200} more in the payload")
    if not entries:
        lines.append("  (none — the collection holds no indexed document)")
    payload = {
        "collection": collection,
        "total": len(entries),
        "documents": entries,
        "hint": (
            "`document_id` addresses a document, `name` its file name; both "
            "are accepted by `get_document_content`"
        ),
    }
    return ToolResult(text="\n".join(lines), payload=payload)


def project_categories(categories: Iterable[str], collection: str) -> ToolResult:
    """``list_categories``: the categories used to scope a search."""
    entries = [str(entry) for entry in categories if str(entry or "").strip()]
    lines = [f"{len(entries)} categorie(s) in `{collection}`"]
    lines.extend(f"- {entry}" for entry in entries)
    if not entries:
        lines.append("  (none — no document of this collection carries one)")
    payload = {
        "collection": collection,
        "total": len(entries),
        "categories": entries,
    }
    return ToolResult(text="\n".join(lines), payload=payload)


def project_document_preview(
    preview: DocumentPreview, config: MCPConfig
) -> ToolResult:
    """``get_document_content``: a window of pages of one document."""
    text, truncated = cut_text(preview.content, config.max_chars_per_hit)
    lines = [
        f"{preview.document_name or 'document'} "
        f"(collection text, page {preview.from_page}"
        + (f" of {preview.total_pages}" if preview.total_pages else "")
        + f", {preview.characters} characters)"
    ]
    if preview.category:
        lines[0] += f", category: {preview.category}"
    lines.append("")
    lines.append(text or "(the document has no text)")
    if preview.next_page and (truncated or preview.truncated):
        lines.append("")
        lines.append(
            f"Truncated — call `get_document_content` again with "
            f"from_page={preview.next_page} for the rest."
        )
    payload = {
        "document_name": preview.document_name,
        "document_id": preview.document_id,
        "relative_path": preview.relative_path,
        "category": preview.category,
        "use_in_search": preview.use_in_search,
        "from_page": preview.from_page,
        "total_pages": preview.total_pages,
        "next_page": preview.next_page,
        "truncated": bool(truncated or preview.truncated),
        "characters": preview.characters,
        "chunks": preview.chunks,
        "page_number": (preview.pages[0].page if preview.pages else None),
        "highlight": preview.highlight,
        "text": text,
    }
    return ToolResult(text="\n".join(lines), payload=payload)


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
        "collection_label": hit.collection_label or None,
        "has_context": bool(hit.left_context or hit.right_context),
    }


def _within_budget(hits: list[Any], config: MCPConfig) -> tuple[list[dict], int]:
    """Hits cut to the budget: ``(entries, dropped)``, at least one always in."""
    entries: list[dict] = []
    used = 0
    dropped = 0
    for hit in hits:
        text, truncated = cut_text(hit.text, config.max_chars_per_hit)
        entry = project_hit(hit)
        entry["text"] = text
        entry["truncated"] = truncated
        if entries and used + len(text) > config.total_char_budget:
            dropped += 1
            continue
        used += len(text)
        entries.append(entry)
    return entries, dropped


def project_search(
    response: SearchResponse, config: MCPConfig, scope: str
) -> ToolResult:
    """``search``: hits under a character budget, plus the id of the query."""
    hits = list(response.hits)
    entries, dropped = _within_budget(hits, config)
    total = len(hits)
    truncated = bool(dropped) or any(entry["truncated"] for entry in entries)
    display = scope if isinstance(scope, str) else ", ".join(scope)

    lines = [
        f"{total} hit(s) for {response.query!r} in `{display}`"
        + (
            f" (query_response_id={response.query_response_id})"
            if response.query_response_id is not None
            else ""
        )
    ]
    if response.collection_names:
        lines[0] += f" — collections: {', '.join(response.collection_names)}"
    lines.append("")
    for index, entry in enumerate(entries, start=1):
        where = entry["document_name"] or "document"
        if entry["page_number"] is not None:
            where += f", p.{entry['page_number']}"
        if entry["collection_label"] and len(response.collection_names) > 1:
            where += f" [{entry['collection_label']}]"
        if entry["score"] is not None:
            where += f", score {entry['score']}"
        lines.append(f"[{index}] {where}")
        lines.append(entry["text"] or "(no text)")
        lines.append("")
    if dropped:
        lines.append(
            f"Dropped {dropped} hit(s) to stay under the "
            f"{config.total_char_budget}-character budget — narrow the query "
            "or lower `max_results` for all of them."
        )
    if response.query_response_id is not None:
        lines.append(
            f"Keep `query_response_id` {response.query_response_id} to ask "
            "`generate_answer` about these hits."
        )
    if not entries:
        lines.append(
            "No hit — try a broader query, `hybrid_search=true`, a lower "
            "`min_similarity`, or another collection."
        )
    payload = {
        "query": response.query,
        "query_response_id": response.query_response_id,
        "collection": scope if isinstance(scope, str) else list(scope),
        "collection_display_name": display,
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
    return ToolResult(text="\n".join(lines).rstrip(), payload=payload)


def project_rewritten_query(rewritten: str, original: str) -> ToolResult:
    """``rewrite_query``: the standalone retrieval query."""
    text = f"Rewritten query:\n{rewritten}"
    if rewritten.strip() != original.strip():
        text += f"\n(original: {original!r})"
    return ToolResult(
        text=text,
        payload={"rewritten_query": rewritten, "original_query": original},
    )


def project_answer(answer: Answer, query_response_id: int) -> ToolResult:
    """``generate_answer``: the answer and the sources it quotes."""
    citations = [
        {
            key: entry.get(key)
            for key in ("document_name", "document", "page", "text", "score")
            if isinstance(entry, dict) and key in entry
        }
        for entry in answer.citations
        if isinstance(entry, dict)
    ]
    lines = ["Answer:"]
    lines.append(answer.answer or "(the model returned no text)")
    if answer.answer_translated:
        lines.append("")
        lines.append("Translated answer:")
        lines.append(answer.answer_translated)
    if citations:
        lines.append("")
        lines.append(f"{len(citations)} citation(s):")
        lines.extend(f"- {entry}" for entry in citations[:20])
    if answer.generation_time is not None:
        lines.append(f"(generated in {answer.generation_time:.1f}s)")
    payload = {
        "response_id": answer.response_id,
        "query_response_id": query_response_id,
        "answer": answer.answer,
        "answer_translated": answer.answer_translated,
        "generation_time": answer.generation_time,
        "citations": citations,
    }
    return ToolResult(text="\n".join(lines), payload=payload)


# --- history -----------------------------------------------------------------
def project_history_entry(entry: SearchHistory, config: MCPConfig) -> dict:
    """One stored search: the query, its options and its answers."""
    answers = [
        {
            "response_id": answer.response_id,
            "is_generative": answer.is_generative,
            "generated_answer": cut_text(
                answer.generated_answer, config.max_chars_per_hit
            )[0],
            "rate_value": answer.rate_value,
            "rate_comment": answer.rate_comment,
            "generation_time": answer.generation_time,
        }
        for answer in entry.answers
    ]
    hits = []
    try:
        for hit in SearchResponse(
            query=entry.query,
            query_response_id=entry.query_response_id,
            results=entry.results,
            detailed_results=entry.detailed_results,
        ).hits[: config.max_results]:
            projected = project_hit(hit)
            projected["text"], projected["truncated"] = cut_text(
                hit.text, config.max_chars_per_hit
            )
            hits.append(projected)
    except Exception:  # pragma: no cover - a malformed history row
        hits = []
    return {
        "query_id": entry.query_id,
        "query_response_id": entry.query_response_id,
        "query": entry.query,
        "created_on": entry.created_on,
        "collection_name": entry.collection_name,
        "collection_names": entry.collection_names,
        "query_options": entry.query_options,
        "total_hits": len(entry.detailed_results or []),
        "hits": hits,
        "answers": answers,
    }


def project_history(
    entries: Sequence[SearchHistory], config: MCPConfig, limit: int | None = None
) -> ToolResult:
    """``list_search_history``: recent searches of this account."""
    cap = config.max_history_entries
    if limit is not None:
        # A limit of 0 or a negative one is not "none": without the floor it
        # would slice off the newest entries instead of returning nothing.
        cap = max(1, min(int(limit), cap))
    kept = list(entries)[:cap]
    projected = [project_history_entry(entry, config) for entry in kept]
    lines = [
        f"{len(projected)} stored search(es)"
        + (f" of {len(entries)}" if len(entries) > len(projected) else "")
    ]
    for entry in projected:
        when = f" ({entry['created_on']})" if entry["created_on"] else ""
        lines.append(
            f"- [{entry['query_response_id']}] {entry['query']!r}"
            f" in `{entry['collection_name'] or '?'}`{when}"
        )
    if not projected:
        lines.append("  (none — this account has not searched yet)")
    elif len(entries) > len(projected):
        lines.append(
            f"  … {len(entries) - len(projected)} older entries left out; "
            "`get_search(query_response_id)` reads one of them"
        )
    payload = {
        "total": len(projected),
        "reported": len(entries),
        "history": projected,
    }
    return ToolResult(text="\n".join(lines), payload=payload)


def project_search_detail(entry: SearchHistory, config: MCPConfig) -> ToolResult:
    """``get_search``: one stored search with its hits and answers."""
    projected = project_history_entry(entry, config)
    lines = [
        f"[{projected['query_response_id']}] {projected['query']!r}"
        f" in `{projected['collection_name'] or '?'}`"
    ]
    if projected["created_on"]:
        lines[0] += f" ({projected['created_on']})"
    lines.append(
        f"{projected['total_hits']} hit(s), {len(projected['answers'])} answer(s)"
    )
    for answer in projected["answers"]:
        text, _ = cut_text(answer["generated_answer"], config.max_chars_per_hit)
        if text:
            lines.append("")
            lines.append("Answer:")
            lines.append(text)
    return ToolResult(
        text="\n".join(lines),
        payload=projected,
    )
