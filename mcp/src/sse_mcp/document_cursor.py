"""
document_cursor.py
------------------

Opaque, validated continuation cursors for ``get_document_content``.

A cursor repeats a deterministic API window by ``document_id`` (never by the
original ``text_id``, which would force the backend back to the hit's page),
the chunk type and the character offset inside that window.  Collection
permissions and ``SSE_MCP_ALLOW_COLLECTIONS`` are checked again on every use.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import asdict, dataclass
from typing import Any

CURSOR_VERSION = 1
MAX_CURSOR_CHARS = 4096
MAX_WINDOW_PAGES = 200


class CursorError(ValueError):
    """A continuation cursor is malformed or outside the supported bounds."""


@dataclass(frozen=True)
class DocumentCursor:
    collection: str
    document_id: int | None
    document_name: str
    chunk_type: str
    from_page: int
    max_pages: int
    offset: int = 0

    @property
    def selector(self) -> int | str:
        if self.document_id is not None:
            return self.document_id
        if self.document_name.strip():
            return self.document_name
        raise CursorError("the cursor names no document")

    def encode(self) -> str:
        payload = {"v": CURSOR_VERSION, **asdict(self)}
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, encoded: str) -> "DocumentCursor":
        if not isinstance(encoded, str) or not encoded.strip():
            raise CursorError("cursor must be nonempty text")
        text = encoded.strip()
        if len(text) > MAX_CURSOR_CHARS:
            raise CursorError("cursor is too long")
        try:
            padding = "=" * (-len(text) % 4)
            raw = base64.b64decode(text + padding, altchars=b"-_", validate=True)
            payload: Any = json.loads(raw.decode("utf-8"))
        except (
            ValueError,
            UnicodeError,
            binascii.Error,
            json.JSONDecodeError,
        ) as exc:
            raise CursorError("cursor is not a valid document continuation") from exc
        if not isinstance(payload, dict):
            raise CursorError("cursor payload must be an object")
        expected = {
            "v",
            "collection",
            "document_id",
            "document_name",
            "chunk_type",
            "from_page",
            "max_pages",
            "offset",
        }
        if set(payload) != expected or payload.get("v") != CURSOR_VERSION:
            raise CursorError("unsupported or incomplete document cursor")

        def integer(
            name: str, minimum: int, maximum: int, *, optional: bool = False
        ):
            value = payload.get(name)
            if optional and value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int):
                raise CursorError(f"cursor field {name} must be an integer")
            if not minimum <= value <= maximum:
                raise CursorError(f"cursor field {name} is out of range")
            return value

        def string(name: str, *, required: bool = False) -> str:
            value = payload.get(name)
            if not isinstance(value, str):
                raise CursorError(f"cursor field {name} must be text")
            if required and not value.strip():
                raise CursorError(f"cursor field {name} cannot be empty")
            return value

        cursor = cls(
            collection=string("collection", required=True),
            document_id=integer("document_id", 1, 2**63 - 1, optional=True),
            document_name=string("document_name"),
            chunk_type=string("chunk_type"),
            from_page=integer("from_page", 1, 1000000),
            max_pages=integer("max_pages", 1, MAX_WINDOW_PAGES),
            offset=integer("offset", 0, 1000000000),
        )
        _ = cursor.selector
        try:
            canonical = cursor.encode()
        except UnicodeError as exc:
            raise CursorError("cursor text must contain valid Unicode") from exc
        if canonical != text:
            raise CursorError("cursor is not a canonical document continuation")
        return cursor
