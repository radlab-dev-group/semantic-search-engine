"""
tools/collections.py
--------------------

What exists to search: the collections, the documents of one of them, the
categories used to scope a search, and the text of a single document.

Nothing here mutates anything: a document is read back from the chunks it was
indexed with, so neither the original file nor the vector database is needed.
"""

from __future__ import annotations

from ..client import SSEConnection
from ..config import MCPConfig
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


def build(config: MCPConfig, connection: SSEConnection) -> list[ToolSpec]:
    """The read tools over collections and documents."""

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
        collection: str,
        document: str | int | None = None,
        text_id: int | None = None,
        from_page: int = 1,
        max_pages: int | None = None,
        chunk_type: str | None = None,
    ) -> ToolResult:
        """Text of one document, a window of pages at a time."""
        name = resolve_collection(config, collection)
        identified = document if document not in (None, "") else None
        if identified is None and text_id is None:
            raise tool_error(
                "`document` (its name or its `document_id`) or `text_id` is "
                "required — `list_documents` gives both"
            )
        preview = connection.call(
            "get_document_content",
            lambda: connection.client.document_content(
                name,
                identified,
                from_page=from_page or None,
                max_pages=max_pages,
                chunk_type=chunk_type,
                text_id=text_id,
            ),
            collection=name,
        )
        return project_document_preview(preview, config)

    return [
        ToolSpec(
            name="list_collections",
            title="List collections",
            description=(
                "Collections visible to this account, with their document "
                "counts, the generative model they default to and how they are "
                "shared. Call this first whenever no collection was named: "
                "its `name` values are what every other tool takes as "
                "`collection`."
            ),
            fn=list_collections,
        ),
        ToolSpec(
            name="list_documents",
            title="List documents",
            description=(
                "Documents of one collection, with their `document_id`; "
                "`use_in_search: false` marks a document which is indexed but "
                "kept out of the search. The `document_id` and `name` of an "
                "entry are what `get_document_content` accepts."
            ),
            fn=list_documents,
        ),
        ToolSpec(
            name="list_categories",
            title="List categories",
            description=(
                "Distinct categories of one collection. Pass them as "
                "`categories` of `search` to restrict it to part of a "
                "corpus."
            ),
            fn=list_categories,
        ),
        ToolSpec(
            name="get_document_content",
            title="Read a document",
            description=(
                "Text of one document, served in a window of pages. Identify "
                "it by `document` (name or `document_id`) or by `text_id` of "
                "a search hit. While the answer reports `truncated` and a "
                "`next_page`, call it again with `from_page` set to that page "
                "to read the rest."
            ),
            fn=get_document_content,
        ),
    ]
