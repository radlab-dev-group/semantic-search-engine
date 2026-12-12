"""
tools/collections.py
--------------------

Collections, documents, categories and losslessly continuable document text.
Every tool is read-only with respect to both the corpus and the history.
"""

from __future__ import annotations

from ..client import ConnectionLike
from ..config import MCPConfig
from ..document_cursor import CursorError, DocumentCursor, MAX_WINDOW_PAGES
from ..errors import tool_error
from ..projection import (
    ToolResult,
    project_categories,
    project_collections,
    project_document_preview,
    project_documents,
)
from .scope import resolve_collection
from .spec import ToolSpec


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
    def list_collections() -> ToolResult:
        """Collections this account can search."""
        collections = connection.call(
            "list_collections", connection.client.list_collections
        )
        return project_collections(collections, config)

    def list_documents(collection: str) -> ToolResult:
        """Documents of one collection, with their identifiers."""
        name = resolve_collection(config, collection)
        documents = connection.call(
            "list_documents",
            lambda: connection.client.list_document_details(name),
            collection=name,
        )
        return project_documents(documents, name)

    def list_categories(collection: str) -> ToolResult:
        """Categories of one collection, for `categories` of `search`."""
        name = resolve_collection(config, collection)
        categories = connection.call(
            "list_categories",
            lambda: connection.client.list_categories(name),
            collection=name,
        )
        return project_categories(categories, name)

    def get_document_content(
        collection: str | None = None,
        document: str | int | None = None,
        text_id: int | None = None,
        from_page: int = 1,
        max_pages: int | None = None,
        chunk_type: str | None = None,
        cursor: str | None = None,
    ) -> ToolResult:
        """Text of one document, continued losslessly with `next_cursor`."""
        if cursor is not None and cursor.strip():
            # A cursor is self-contained: silently combining it with another
            # selector or page could skip text or switch collections.
            conflicting = (
                collection is not None
                or document not in (None, "")
                or text_id is not None
                or from_page != 1
                or max_pages is not None
                or chunk_type is not None
            )
            if conflicting:
                raise tool_error(
                    "When `cursor` is set, pass only `cursor`; its collection, "
                    "document, chunk type and page are already encoded"
                )
            try:
                continuation = DocumentCursor.decode(cursor)
            except CursorError as exc:
                raise tool_error(f"Invalid document `cursor`: {exc}") from exc
            name = resolve_collection(config, continuation.collection)
            preview = connection.call(
                "get_document_content",
                lambda: connection.client.document_content(
                    name,
                    continuation.selector,
                    from_page=continuation.from_page,
                    max_pages=continuation.max_pages,
                    chunk_type=continuation.chunk_type or None,
                    # Never repeat the original text_id: the backend pins a
                    # text_id read to its hit page and a single page.
                    text_id=None,
                ),
                collection=name,
            )
            return project_document_preview(
                preview, config, collection=name, cursor=continuation
            )

        name = resolve_collection(config, collection)
        identified = document if document not in (None, "") else None
        if isinstance(identified, str):
            identified = identified.strip()
            if not identified:
                identified = None
        if isinstance(identified, bool) or (
            isinstance(identified, int) and identified < 1
        ):
            raise tool_error("`document_id` must be a positive integer")
        if text_id is not None and (isinstance(text_id, bool) or text_id < 1):
            raise tool_error("`text_id` must be a positive integer")
        if identified is None and text_id is None:
            raise tool_error(
                "`document` (its name or `document_id`) or `text_id` is "
                "required — `list_documents` gives both"
            )
        if from_page < 1:
            raise tool_error("`from_page` must be at least 1")
        if max_pages is not None and not 1 <= max_pages <= MAX_WINDOW_PAGES:
            raise tool_error(f"`max_pages` must be between 1 and {MAX_WINDOW_PAGES}")
        preview = connection.call(
            "get_document_content",
            lambda: connection.client.document_content(
                name,
                identified,
                from_page=from_page,
                max_pages=max_pages,
                chunk_type=chunk_type.strip() if chunk_type else None,
                text_id=text_id,
            ),
            collection=name,
        )
        return project_document_preview(
            preview,
            config,
            collection=name,
            prefer_highlight=text_id is not None,
        )

    return [
        ToolSpec(
            name="list_collections",
            title="List collections",
            description=(
                "Collections visible to this account, filtered by the server "
                "allowlist, with document counts and default models. Call it "
                "first when no collection was named; its `name` values are "
                "what every other tool takes as `collection`."
            ),
            fn=list_collections,
        ),
        ToolSpec(
            name="list_documents",
            title="List documents",
            description=(
                "Documents of one allowed collection, with `document_id`; "
                "`use_in_search: false` marks an indexed document excluded "
                "from search. Pass `document_id` or `name` to "
                "`get_document_content`."
            ),
            fn=list_documents,
        ),
        ToolSpec(
            name="list_categories",
            title="List categories",
            description=(
                "Distinct categories of one allowed collection. Pass them as "
                "`categories` of `search` to restrict it to part of a corpus."
            ),
            fn=list_categories,
        ),
        ToolSpec(
            name="get_document_content",
            title="Read a document",
            description=(
                "Text of one document in a bounded character/page window. "
                "Identify it by `document` (name or `document_id`) or a hit's "
                "`text_id`. If `next_cursor` is returned, call this tool again "
                "with ONLY `cursor` equal to it: no text is skipped and a read "
                "started by `text_id` is not pinned to the hit's page. "
                "`previous_cursor` reads backwards within the current window."
            ),
            fn=get_document_content,
        ),
    ]
