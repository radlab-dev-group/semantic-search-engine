"""
budget.py
---------

Hard, representation-local JSON budgets for MCP tool payloads.

MCP sends two representations of one answer: human-readable ``content`` and
machine-readable ``structuredContent``.  Both are bounded independently by
``SSE_MCP_TOTAL_CHAR_BUDGET``.  A structured payload is always kept as valid
JSON: tail items are dropped first, long strings are cut only when they are
the largest remaining consumer, and optional metadata is the last thing to
go.  Essential handles such as ``query_response_id`` survive whenever the
configured budget can physically hold them.
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Iterator

Path = tuple[str | int, ...]

#: Keys a model needs to continue a workflow.  Optional diagnostics and raw
#: configuration are sacrificed before these when an extreme budget demands it.
ESSENTIAL_KEYS = {
    "query_response_id",
    "response_id",
    "collection",
    "collection_name",
    "collection_names",
    "name",
    "document_count",
    "query",
    "document_id",
    "document_name",
    "text_id",
    "from_page",
    "next_page",
    "next_cursor",
    "previous_cursor",
    "truncated",
    "total",
    "returned",
    "dropped_hits",
    "total_hits",
    "hit_offset",
    "returned_hits",
    "next_hit_offset",
    "offset",
    "next_offset",
    "reported",
    "hits",
    "history",
    "collections",
    "documents",
    "categories",
    "citations",
    "answers",
}
MIN_STRING_KEEP = 24
METADATA_RESERVE = 180


def compact_json(value: Any) -> str:
    """The canonical JSON whose length is used by the budget."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


# Characters added when this field is merged into a non-empty JSON object.
TRUNCATION_FLAG_OVERHEAD = len(compact_json({"budget_truncated": True})) - 1


def _clean(value: Any) -> Any:
    """Copy JSON data, replacing non-finite floats which JSON cannot carry."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _at(value: Any, path: Path) -> Any:
    current = value
    for part in path:
        current = current[part]
    return current


def _parent(value: Any, path: Path) -> tuple[Any, str | int]:
    parent = _at(value, path[:-1]) if len(path) > 1 else value
    return parent, path[-1]


def _lists(value: Any, path: Path = ()) -> Iterator[tuple[Path, list[Any]]]:
    if isinstance(value, list):
        yield path, value
        for index, item in enumerate(value):
            yield from _lists(item, (*path, index))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _lists(item, (*path, key))


def _strings(value: Any, path: Path = ()) -> Iterator[tuple[Path, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, (*path, index))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, (*path, key))


def _optional_fields(value: Any, path: Path = ()) -> Iterator[tuple[Path, str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in ESSENTIAL_KEYS:
                yield path, key, item
            yield from _optional_fields(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _optional_fields(item, (*path, index))


def _encoded_len(value: Any) -> int:
    return len(compact_json(value))


def _cut_string(raw: str, wanted: int) -> str:
    """Exactly-bounded string cut, independent of ``projection.cut_text``."""
    limit = max(MIN_STRING_KEEP, wanted)
    if len(raw) <= limit:
        return raw
    if limit == 1:
        return "…"
    return raw[: limit - 1].rstrip() + "…"


def _minimal_payload(original: dict[str, Any], limit: int) -> dict[str, Any]:
    """Last resort for a tiny budget: preserve the workflow handles first."""
    result: dict[str, Any] = {}
    for key in (
        "query_response_id",
        "response_id",
        "collection",
        "collection_name",
        "document_id",
        "text_id",
        "next_cursor",
        "truncated",
    ):
        if key not in original:
            continue
        candidate = {**result, key: original[key]}
        if _encoded_len(candidate) <= limit:
            result = candidate
    return result


def _synchronize_counters(payload: dict[str, Any], original: dict[str, Any]) -> None:
    """Keep list counters and continuation offsets true after fitting."""
    if isinstance(payload.get("hits"), list) and "total_hits" in original:
        total_hits = int(original.get("total_hits") or 0)
        start = int(payload.get("hit_offset") or 0)
        returned = len(payload["hits"])
        payload["returned_hits"] = returned
        payload["next_hit_offset"] = (
            start + returned if start + returned < total_hits else None
        )
    elif isinstance(payload.get("hits"), list):
        total = int(original.get("total") or len(original["hits"]))
        payload["returned"] = len(payload["hits"])
        payload["dropped_hits"] = max(0, total - len(payload["hits"]))
        if payload["dropped_hits"]:
            payload["truncated"] = True
    for key in ("collections", "documents", "categories", "citations"):
        if isinstance(payload.get(key), list) and key in original:
            if len(payload[key]) != len(original[key]):
                payload["returned"] = len(payload[key])
    if isinstance(payload.get("history"), list):
        original_history = original.get("history") or []
        if len(payload["history"]) != len(original_history):
            payload["total"] = len(payload["history"])
        start = int(payload.get("offset") or 0)
        reported = int(original.get("reported") or len(original_history))
        payload["next_offset"] = (
            start + len(payload["history"])
            if start + len(payload["history"]) < reported
            else None
        )
        for fitted_entry, source_entry in zip(payload["history"], original_history):
            if isinstance(fitted_entry, dict) and isinstance(source_entry, dict):
                _synchronize_counters(fitted_entry, source_entry)


def fit_payload(
    value: dict[str, Any], max_chars: int
) -> tuple[dict[str, Any], bool]:
    """Return a valid JSON object no larger than ``max_chars`` characters.

    The second return value says whether anything changed, which lets the
    caller re-render its human-readable block from the very same payload.
    """
    original = _clean(value)
    if _encoded_len(original) <= max_chars:
        return original, False

    payload = copy.deepcopy(original)
    reserve = METADATA_RESERVE if max_chars >= 400 else 24
    target = max(2, max_chars - reserve)
    dropped_items = 0
    cut_strings = 0
    dropped_fields = 0

    while _encoded_len(payload) > target:
        overshoot = _encoded_len(payload) - target
        choices: list[tuple[int, str, Any]] = []
        for path, items in _lists(payload):
            # Keep one item: one truncated hit is more useful than no hit at
            # all, and the first hit carries the best-ranked evidence.
            if len(items) > 1 and path:
                savings = max(1, _encoded_len(items[-1]) + 1)
                choices.append((savings, "list", (path, items)))
        for path, raw in _strings(payload):
            if len(raw) > MIN_STRING_KEEP and path:
                choices.append((len(raw) - MIN_STRING_KEEP, "string", (path, raw)))
        if not choices:
            break
        _, kind, data = max(choices, key=lambda choice: choice[0])
        if kind == "list":
            _, items = data
            items.pop()
            dropped_items += 1
            continue
        path, raw = data
        parent, key = _parent(payload, path)
        # Cut at least 64 characters at a time so the loop stays O(log n),
        # and take the current overshoot into account for one large string.
        wanted = len(raw) - max(64, overshoot + 8)
        parent[key] = _cut_string(raw, wanted)
        cut_strings += 1
        if key == "text" and isinstance(parent, dict):
            parent["truncated"] = True

    while _encoded_len(payload) > target:
        fields = list(_optional_fields(payload))
        if not fields:
            break
        path, key, item = max(fields, key=lambda entry: _encoded_len(entry[2]))
        parent = _at(payload, path) if path else payload
        del parent[key]
        dropped_fields += 1

    _synchronize_counters(payload, original)
    metadata: dict[str, Any] = {"budget_truncated": True}
    if dropped_items:
        metadata["budget_dropped_items"] = dropped_items
    if cut_strings:
        metadata["budget_truncated_strings"] = cut_strings
    if dropped_fields:
        metadata["budget_dropped_fields"] = dropped_fields
    payload.update(metadata)

    if _encoded_len(payload) > max_chars:
        payload = _minimal_payload(
            original, max(2, max_chars - TRUNCATION_FLAG_OVERHEAD)
        )
        payload["budget_truncated"] = True
    if _encoded_len(payload) > max_chars:
        # ``SSE_MCP_TOTAL_CHAR_BUDGET`` starts at 100, so even this branch is
        # reachable only for a handle which alone exceeds the configured cap.
        payload = {"budget_truncated": True}
    return payload, True
