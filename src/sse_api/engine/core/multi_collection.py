"""Pure helpers for searching more than one collection at once.

The module deliberately has no Django, Milvus or PostgreSQL imports: the API
endpoint owns the database work, while the naming, merging and ranking rules
live here so they can be tested on plain dictionaries.

Two aggregation strategies are supported:

``per_collection``
    Every collection contributes up to ``max_results`` hits.  The hits are
    pooled, so ``N`` collections can produce ``N * max_results`` chunks.

``global_limit``
    Every collection contributes candidates which are ranked together by
    ``score`` and cut off at ``max_results`` chunks in total.

Every hit carries its origin (``collection_name``,
``collection_display_name`` and ``original_document_name``).  In a multi
collection search the ``document_name`` is additionally prefixed with the
collection, e.g. ``[Kolekcja B] doc_b1.pdf``, so that two collections can
hold a document with the same file name without the RAG context (and the
citations) becoming ambiguous.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from sse_api.core.validation import (
    COLLECTION_SCOPED_SEARCH_OPTIONS,
    DEFAULT_MULTI_COLLECTION_MODE,
    MULTI_COLLECTION_MODES,
    PER_COLLECTION_SEARCH_OPTIONS_KEY,
)

#: Search options which name documents, categories or templates of *one*
#: collection.  They are *scope* filters, not tuning knobs: they must never
#: be merged into one global dictionary (a category of collection A says
#: nothing about collection B), but they are applied per collection -- a
#: flat ``categories`` list applies to every searched collection, while
#: ``collection_search_options`` can name different categories (or
#: documents, paths, templates) for different collections, limiting the
#: documents of each collection to its own categories.  Defined next to the
#: request validator, which allows only these keys in a per-collection entry.
COLLECTION_SCOPED_OPTIONS = COLLECTION_SCOPED_SEARCH_OPTIONS

#: Key of the per-collection scope filters inside a search-options dict::
#:
#:     {
#:         "max_results": 20,
#:         "collection_search_options": {
#:             "col_a": {"categories": ["Sport"]},
#:             "col_b": {"categories": ["Rozrywka"], "documents": ["b.pdf"]},
#:         },
#:     }
#:
#: The flat (top-level) scope filters apply to every collection; an entry
#: of this map overrides them for the named collection only.  Entries hold
#: scope filters only -- the tuning knobs are shared by the whole search.
PER_COLLECTION_OPTIONS_KEY = PER_COLLECTION_SEARCH_OPTIONS_KEY

# ---------------------------------------------------------------------------
# Merging the tuning of several collections.  The collections of one search
# are peers -- none has priority -- so when their settings disagree the
# "larger" value wins, read as the more permissive one: a collection is
# never searched more narrowly in a multi-collection query than on its own.
# ---------------------------------------------------------------------------

#: Counts, limits and fusion weights: ``max`` wins.  A larger limit only
#: adds candidates.  (The engine normalises the two fusion weights, so the
#: merged pair keeps working even when it no longer sums to one.)
MAX_MERGE_NUMERIC_OPTIONS = frozenset(
    {
        "max_results",
        "rerank_max_results",
        "rrf_k",
        "max_chunks_per_document",
        "dense_weight",
        "lexical_weight",
    }
)

#: Cutoffs: ``min`` wins.  For ``min_similarity`` the numerically larger
#: value is the *stricter* one and would drop hits another collection
#: returns on its own, so the permissive (smaller) value wins -- and a
#: collection without a cutoff means no cutoff.  One of the two deliberate
#: exceptions to the literal "larger wins".
MIN_MERGE_NUMERIC_OPTIONS = frozenset({"min_similarity"})

#: Switches which add work or candidates: OR, ``True`` wins, so hybrid
#: search or reranking enabled for any collection is enabled for the query.
OR_MERGE_BOOL_OPTIONS = frozenset(
    {
        "hybrid_search",
        "rerank_results",
        "return_with_factored_fields",
    }
)

#: Switches which *remove* candidates: AND.  ``lexical_only`` turns off the
#: dense half of the search, so the permissive value (``False``) wins unless
#: every collection asks for lexical-only search -- the second deliberate
#: exception to the literal "larger wins".
AND_MERGE_BOOL_OPTIONS = frozenset({"lexical_only"})

#: List options merged by union (order-preserving, de-duplicated).
#: ``keywords`` are search terms, not a scope filter, so they are shared.
UNION_MERGE_LIST_OPTIONS = frozenset({"keywords"})

PROVENANCE_KEYS = (
    "collection_name",
    "collection_display_name",
    "original_document_name",
)


def dedupe_collection_names(names: Iterable[Any]) -> list[str]:
    """Trim and de-duplicate collection names, keeping the original order."""
    unique: list[str] = []
    seen: set[str] = set()
    for name in names or []:
        if not isinstance(name, str):
            continue
        cleaned = name.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)
    return unique


def collection_display_name(collection: Any) -> str:
    """Human readable name of a collection, falling back to its identifier."""
    display = getattr(collection, "display_name", None)
    name = getattr(collection, "name", None)
    return str(display or name or "")


def document_label(display_name: str, document_name: str) -> str:
    """Prefix a document with the collection it came from."""
    return f"[{display_name}] {document_name}"


def numeric_score(value: Any) -> float:
    """A finite float score; missing, non-numeric or infinite scores are 0.0."""
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def result_score(item: dict) -> float:
    """Relevance used when hits from several collections compete.

    Raw ``score`` values are not comparable between collections: one
    collection can report cosine similarities while another reports RRF
    fusion values or FTS scores, so the global cut in
    :func:`aggregate_results` could keep only the collection with the
    highest raw scale.  ``score_normalized`` is the same relevance mapped
    onto ``[0, 1]`` by the collection's own search (see
    ``normalize_relevance``) and is monotonic in the raw score within a
    collection, so it preserves the per-collection order while making the
    cross-collection cut fair.  It wins whenever it is present; raw
    ``score`` and ``rerank_score`` remain fallbacks for callers which keep
    neither.  Note there is no flag distinguishing a reranker-rewritten
    ``score`` from a retrieval one, so an item carrying a stale
    pre-rerank ``score_normalized`` ranks by the latter; both orderings
    stay on a common ``[0, 1]`` basis.
    """
    normalized = item.get("score_normalized")
    if normalized is not None:
        return numeric_score(normalized)
    for key in ("score", "rerank_score"):
        if item.get(key) is not None:
            return numeric_score(item.get(key))
    return 0.0


def shared_search_options(options: dict | None) -> dict:
    """Copy of ``options`` without filters bound to a single collection."""
    return {
        key: value
        for key, value in (options or {}).items()
        if key not in COLLECTION_SCOPED_OPTIONS
    }


def _merge_number(value: Any) -> float | int | None:
    """Numeric value of ``value`` (also from a form string), else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        return int(number) if number.is_integer() else number
    return None


def _merge_bool(value: Any) -> bool | None:
    """Boolean value of ``value`` (also from a form string), else ``None``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return None


def merge_search_options_max(*option_dicts: dict | None) -> dict:
    """Merge the tuning of peer sources; the larger value wins.

    The sources are the settings of the searched collections -- peers,
    none of which has priority.  Collection-scoped filters
    (:data:`COLLECTION_SCOPED_OPTIONS`) and the per-collection map
    (:data:`PER_COLLECTION_OPTIONS_KEY`) are *not* part of this merge --
    they are scope, not tuning, and are resolved per collection by
    :func:`scoped_search_options`.

    Rules per key ("larger" read as "more permissive"):

    - counts/limits and fusion weights
      (:data:`MAX_MERGE_NUMERIC_OPTIONS`): ``max``;
    - ``min_similarity`` (:data:`MIN_MERGE_NUMERIC_OPTIONS`): ``min``;
    - switches which add candidates (:data:`OR_MERGE_BOOL_OPTIONS`): OR;
    - ``lexical_only`` (:data:`AND_MERGE_BOOL_OPTIONS`): AND;
    - ``keywords`` (:data:`UNION_MERGE_LIST_OPTIONS`): union, order kept;
    - anything else (enums, strings, unknown keys): the last non-``None``
      value wins.

    ``None`` values are ignored here, so a source which does not mention a
    key never erases a value another source set.  (For *complete*
    collection settings, where a missing cutoff means "no cutoff", see
    :func:`merge_multi_collection_search_options`.)
    """
    merged: dict[str, Any] = {}
    for options in option_dicts:
        if not isinstance(options, dict):
            continue
        for key, value in options.items():
            if value is None:
                continue
            if key in COLLECTION_SCOPED_OPTIONS or key == PER_COLLECTION_OPTIONS_KEY:
                continue
            if key in MAX_MERGE_NUMERIC_OPTIONS or key in MIN_MERGE_NUMERIC_OPTIONS:
                number = _merge_number(value)
                if number is None:
                    merged[key] = value
                    continue
                current = _merge_number(merged.get(key))
                if current is None:
                    merged[key] = number
                elif key in MAX_MERGE_NUMERIC_OPTIONS:
                    merged[key] = max(current, number)
                else:
                    merged[key] = min(current, number)
            elif key in OR_MERGE_BOOL_OPTIONS or key in AND_MERGE_BOOL_OPTIONS:
                flag = _merge_bool(value)
                if flag is None:
                    merged[key] = value
                    continue
                current = _merge_bool(merged.get(key))
                if current is None:
                    merged[key] = flag
                elif key in OR_MERGE_BOOL_OPTIONS:
                    merged[key] = current or flag
                else:
                    merged[key] = current and flag
            elif key in UNION_MERGE_LIST_OPTIONS and isinstance(
                value, (list, tuple)
            ):
                existing = merged.get(key)
                combined = list(existing) if isinstance(existing, list) else []
                for item in value:
                    if item not in combined:
                        combined.append(item)
                merged[key] = combined
            else:
                merged[key] = value
    return merged


def _per_collection_entry(options: dict | None, collection_name: str | None) -> dict:
    """The ``collection_search_options[collection_name]`` entry, or ``{}``."""
    if not isinstance(options, dict) or not collection_name:
        return {}
    per_collection = options.get(PER_COLLECTION_OPTIONS_KEY)
    if not isinstance(per_collection, dict):
        return {}
    entry = per_collection.get(collection_name)
    return dict(entry) if isinstance(entry, dict) else {}


def scoped_search_options(
    options: dict | None, collection_name: str | None = None
) -> dict:
    """Scope filters of ``options`` for one collection.

    Flat scoped keys (``categories``, ``documents``, ...) apply to every
    collection; the ``collection_search_options[collection_name]`` entry
    overrides them for that collection only.  This is what makes different
    categories per collection possible: each collection is limited to its
    own categories, without those categories becoming a global tuning
    parameter of the other collections.
    """
    scoped = {
        key: value
        for key, value in (options or {}).items()
        if key in COLLECTION_SCOPED_OPTIONS and value is not None
    }
    for key, value in _per_collection_entry(options, collection_name).items():
        if key in COLLECTION_SCOPED_OPTIONS and value is not None:
            scoped[key] = value
    return scoped


def _explicit_tuning(options: dict | None) -> dict:
    """Tuning values a chat/request sends explicitly (no scope, no ``None``)."""
    if not isinstance(options, dict):
        return {}
    return {
        key: value
        for key, value in options.items()
        if value is not None
        and key not in COLLECTION_SCOPED_OPTIONS
        and key != PER_COLLECTION_OPTIONS_KEY
    }


def merge_multi_collection_search_options(
    collection_profiles: Iterable[tuple[str, dict | None]],
    request_options: dict | None = None,
    chat_options: dict | None = None,
    defaults: dict | None = None,
) -> tuple[dict, dict[str, dict]]:
    """Effective search options for a search over several collections.

    1. **All parameters of all collections are checked.**  Every
       collection's settings -- ``defaults`` (the engine's global defaults)
       completed with its saved profile, i.e. exactly what it would be
       searched with on its own -- are merged key by key with
       :func:`merge_search_options_max`: where the collections disagree,
       the larger (more permissive) value wins.  In these complete
       settings a missing cutoff is the collection's own behaviour ("no
       cutoff"), so ``min_similarity`` survives only if every collection
       has one, and ``lexical_only`` only if every collection asks for it.
    2. **The chat and the request go on top.**  A tuning value the chat
       (``chat_options``) or the request (``request_options``, highest)
       sends explicitly wins -- the same "collection + options" rule as
       for a single collection.
    3. **Scope stays per collection.**  For each collection: its profile's
       scope filters, then the flat filters of the chat and the request,
       each overridden by that source's ``collection_search_options``
       entry for the collection (:func:`scoped_search_options`).  The
       categories of one collection limit only its own documents and never
       touch the tuning of the others.

    Returns
    -------
    ``(shared, per_collection)``: ``shared`` is the tuning every collection
    is searched with (the aggregation limit comes from it, and it is stored
    with the query); ``per_collection`` maps each collection name to
    ``shared`` plus that collection's scope filters -- complete options,
    ready for the engine without applying the collection profile again.
    """
    base = dict(defaults) if isinstance(defaults, dict) else {}
    collections: list[tuple[str, dict]] = []
    for name, profile in collection_profiles or []:
        if not name:
            continue
        settings = dict(base)
        if isinstance(profile, dict):
            settings.update(
                {key: value for key, value in profile.items() if value is not None}
            )
        collections.append((name, settings))
    all_settings = [settings for _, settings in collections]

    shared = merge_search_options_max(*all_settings)
    # Complete settings: a collection without a cutoff has no cutoff, and a
    # collection without ``lexical_only`` searches dense + lexical -- both
    # the permissive behaviour, which wins over the stricter collections.
    for key in MIN_MERGE_NUMERIC_OPTIONS:
        values = [_merge_number(settings.get(key)) for settings in all_settings]
        if any(value is not None for value in values) and any(
            value is None for value in values
        ):
            shared[key] = None
    for key in AND_MERGE_BOOL_OPTIONS:
        flags = [_merge_bool(settings.get(key)) for settings in all_settings]
        if any(flag is not None for flag in flags):
            shared[key] = all(flag is True for flag in flags)
    for key, value in base.items():
        if key not in COLLECTION_SCOPED_OPTIONS:
            shared.setdefault(key, value)

    for source in (chat_options, request_options):
        shared.update(_explicit_tuning(source))

    per_collection: dict[str, dict] = {}
    for name, settings in collections:
        scoped: dict[str, Any] = {}
        for source in (settings, chat_options, request_options):
            scoped.update(scoped_search_options(source, name))
        per_collection[name] = {**shared, **scoped}
    return shared, per_collection


def merge_chat_search_options(
    chat_options: dict | None, message_options: dict | None
) -> dict:
    """Options of a chat message with the chat's saved options underneath.

    The message wins for scalars it explicitly sends (a hierarchy, unlike
    the peer merge between collections); keys it does not send are
    inherited from the chat, so a client which sends only ``chat_id``,
    ``user_message`` and generation ``options`` keeps the search settings
    the chat was opened with.  The per-collection map is merged per
    collection and per key, the message winning per key.  ``None`` values
    never erase a saved value.
    """
    merged: dict[str, Any] = {}
    for source in (chat_options, message_options):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            if value is None or key == PER_COLLECTION_OPTIONS_KEY:
                continue
            merged[key] = value
    per_collection: dict[str, dict] = {}
    for source in (chat_options, message_options):
        if not isinstance(source, dict):
            continue
        entries = source.get(PER_COLLECTION_OPTIONS_KEY)
        if not isinstance(entries, dict):
            continue
        for name, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            per_collection.setdefault(name, {}).update(
                {key: value for key, value in entry.items() if value is not None}
            )
    if per_collection:
        merged[PER_COLLECTION_OPTIONS_KEY] = per_collection
    return merged


def annotate_item(
    item: dict,
    collection: Any,
    *,
    rename_document: bool,
    document_name: str | None = None,
) -> dict:
    """Copy of one detailed result / stats row with its collection provenance.

    ``document_name`` is the key of a stats row; for detailed results it is
    read from the item itself.  When ``rename_document`` is true the returned
    item also carries an annotated ``document_name``.
    """
    annotated = dict(item)
    original = document_name or str(item.get("document_name") or "")
    display = collection_display_name(collection)
    annotated["original_document_name"] = original
    annotated["collection_name"] = getattr(collection, "name", None)
    annotated["collection_display_name"] = display
    if rename_document:
        annotated["document_name"] = document_label(display, original)
    return annotated


def annotate_results(
    results: dict | None,
    collection: Any,
    *,
    rename_document: bool = False,
) -> dict:
    """Annotate ``stats`` and ``detailed_results`` of one collection search.

    The input is never modified; controllers sometimes keep their own
    reference to the result dictionary.  A single-collection search keeps the
    original document names (``rename_document=False``) so the UI behaves as
    before, but still records where each fragment came from.
    """
    if not isinstance(results, dict):
        return {}
    annotated_results = dict(results)

    detailed = results.get("detailed_results")
    if isinstance(detailed, dict):
        annotated_results["detailed_results"] = {
            key: (
                annotate_item(value, collection, rename_document=rename_document)
                if isinstance(value, dict)
                else value
            )
            for key, value in detailed.items()
        }
    elif isinstance(detailed, (list, tuple)):
        annotated_results["detailed_results"] = [
            annotate_item(value, collection, rename_document=rename_document)
            if isinstance(value, dict)
            else value
            for value in detailed
        ]

    stats = results.get("stats")
    if isinstance(stats, dict):
        annotated_stats = {}
        for doc_name, value in stats.items():
            key = (
                document_label(collection_display_name(collection), str(doc_name))
                if rename_document
                else str(doc_name)
            )
            if isinstance(value, dict):
                annotated_stats[key] = annotate_item(
                    value,
                    collection,
                    rename_document=rename_document,
                    document_name=str(doc_name),
                )
            else:
                annotated_stats[key] = value
        annotated_results["stats"] = annotated_stats

    return annotated_results


def detailed_items(results: dict | None) -> list[dict]:
    """Detailed results of one collection as a list of dictionaries."""
    if not isinstance(results, dict):
        return []
    detailed = results.get("detailed_results") or {}
    values = detailed.values() if isinstance(detailed, dict) else detailed
    return [dict(item) for item in values if isinstance(item, dict)]


def _rescale_stats(stats: dict) -> dict:
    """Recalculate the share of the total score mass over all collections.

    ``get_accumulated_docs_by_rank_perc`` expects every stats row to have
    ``score_weighted_scaled``; leaving the per-collection values would make a
    five-collection search claim 500% of the rank mass.  A zero total gets a
    uniform share so the generation step still sees a complete mapping.
    """
    rows = {key: dict(value) for key, value in stats.items() if isinstance(value, dict)}
    total = sum(numeric_score(row.get("score_weighted")) for row in rows.values())
    uniform = 1.0 / len(rows) if rows else 0.0
    for row in rows.values():
        row["score_weighted_scaled"] = (
            numeric_score(row.get("score_weighted")) / total if total > 0 else uniform
        )
    return rows


def aggregate_results(
    detailed: list[dict],
    stats: dict,
    *,
    mode: str,
    max_results: int,
) -> tuple[list[dict], dict]:
    """Merge annotated hits of all collections into one result set.

    Returns ``(detailed_results, stats)``.  In ``global_limit`` mode the hits
    are sorted globally by score (stable, with the collection order as the
    tie-breaker) and cut to ``max_results``.  Stats are restricted to the
    documents which survived the cut and their score shares are recomputed
    globally.
    """
    if mode not in MULTI_COLLECTION_MODES:
        mode = DEFAULT_MULTI_COLLECTION_MODE
    limit = max(0, int(max_results or 0))
    items = [dict(item) for item in detailed if isinstance(item, dict)]

    if mode == "global_limit":
        indexed = list(enumerate(items))
        indexed.sort(key=lambda pair: (-result_score(pair[1]), pair[0]))
        items = [item for _, item in indexed[:limit]]

    kept_documents = {
        item.get("document_name") for item in items if item.get("document_name")
    }
    final_stats = {
        key: dict(value)
        for key, value in (stats or {}).items()
        if key in kept_documents and isinstance(value, dict)
    }

    # A collection can return a chunk whose document did not make it into the
    # display stats (e.g. a page-less chunk).  Generation selects documents
    # from stats, so such a chunk would otherwise never reach the model.
    for item in items:
        name = item.get("document_name")
        if not name or name in final_stats:
            continue
        final_stats[name] = {
            "document_name": name,
            "original_document_name": item.get("original_document_name") or name,
            "collection_name": item.get("collection_name"),
            "collection_display_name": item.get("collection_display_name"),
            "hits": 1,
            "pages_count": 1,
            "score_weighted": result_score(item),
        }

    return items, _rescale_stats(final_stats)
