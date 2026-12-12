"""
test_projection.py
------------------

The character budget is a rule of the server, so it is tested against a canned
body: what a hit keeps, where the text is cut, what the budget drops, and
whether the text block a text-only client shows is still readable.
"""

from __future__ import annotations

import pytest
from sse_lib import (
    Answer,
    Collection,
    DocumentPreview,
    DocumentRef,
    SearchHistory,
    SearchResponse,
)

from sse_mcp.config import load_config
from sse_mcp.projection import (
    cut_text,
    finalize_result,
    project_answer,
    project_categories,
    project_collection,
    project_collections,
    project_document_preview,
    project_documents,
    project_history,
    project_search,
    project_search_detail,
)

from support import (  # noqa: E402 - the tests directory is on sys.path
    answer_body,
    collections_body,
    document_content_body,
    documents_body,
    hit,
    history_body,
    history_entry,
    search_body,
)


def config(**overrides) -> object:
    """A configuration for the projectors."""
    env = {"SSE_API_HOST": "http://x", "SSE_API_TOKEN": "t"}
    return load_config({**env, **overrides})


# --- cut_text ----------------------------------------------------------------
@pytest.mark.parametrize(
    "text,limit,expected",
    [
        ("short", 100, ("short", False)),
        ("", 10, ("", False)),
        (None, 10, ("", False)),
        ("One. Two. Three.", 10, ("One. Two.", True)),
        ("abcdefghij", 5, ("abcd…", True)),
        ("abc", 0, ("", True)),
    ],
)
def test_cut_text(text, limit, expected) -> None:
    assert cut_text(text, limit) == expected


def test_cut_text_keeps_the_half_when_no_sentence_is_near() -> None:
    text = "x" * 10 + ". " + "y" * 200
    cut, truncated = cut_text(text, 20)
    assert truncated
    assert len(cut) <= 21


# --- collections and documents ----------------------------------------------
def test_project_collections() -> None:
    body = collections_body("alpha", "beta")
    result = project_collections(
        [Collection.from_api(entry) for entry in body["collections"]], config()
    )
    assert result.payload["total"] == 2
    first = result.payload["collections"][0]
    assert first["name"] == "alpha"
    assert first["document_count"] == 10
    assert first["default_generative_model"] == "model-a"
    assert first["sharing"]["scope"] == "organisation"
    assert "- alpha — Alpha (10 documents, 9 active)" in result.text
    assert "SSE_MCP_DEFAULT_COLLECTION" in result.payload["hint"]


def test_project_collections_respects_the_allow_list() -> None:
    body = collections_body("alpha", "beta")
    collections = [Collection.from_api(entry) for entry in body["collections"]]
    result = project_collections(
        collections, config(SSE_MCP_ALLOW_COLLECTIONS="beta")
    )
    assert [entry["name"] for entry in result.payload["collections"]] == ["beta"]
    assert "SSE_MCP_ALLOW_COLLECTIONS" in result.text


def test_project_collections_of_an_empty_account() -> None:
    result = project_collections([], config())
    assert "none" in result.text
    assert result.payload["collections"] == []


def test_project_collection_caps_the_description() -> None:
    collection = Collection.from_api({"name": "a", "description": "x" * 900})
    assert len(project_collection(collection)["description"]) <= 301


def test_project_documents() -> None:
    body = documents_body("a.pdf", "b.pdf", "c.pdf")
    refs = [DocumentRef.from_api(entry) for entry in body["documents"]]
    result = project_documents(refs, "alpha")
    assert result.payload["total"] == 3
    assert result.payload["documents"][2] == {
        "name": "c.pdf",
        "document_id": 2,
        "use_in_search": False,
    }
    assert "[excluded from search]" in result.text
    assert "1 excluded from the search" in result.text


def test_project_categories() -> None:
    result = project_categories(["rules", "annex"], "alpha")
    assert result.payload["categories"] == ["rules", "annex"]
    assert "- rules" in result.text


def test_project_document_preview_marks_the_window() -> None:
    preview = DocumentPreview.from_api(
        document_content_body("First page. " * 400, max_chars_per_hit=1200)
    )
    cfg = config(SSE_MCP_MAX_DOCUMENT_CHARS="1200")
    result = finalize_result(
        project_document_preview(preview, cfg, collection="alpha"), cfg
    )
    assert result.payload["truncated"] is True
    assert result.payload["next_page"] == 3
    assert result.payload["next_cursor"]
    assert len(result.payload["text"]) <= 1201
    assert "only `cursor=" in result.text


# --- search ------------------------------------------------------------------
def search_response(body) -> SearchResponse:
    """A response built from a canned body."""
    return SearchResponse.from_api(body)


def test_project_search_keeps_the_fields_and_drops_the_context() -> None:
    body = search_body(hit(), hit(document_name="second.pdf", page_number=3))
    result = project_search(search_response(body), config(), "alpha")
    entry = result.payload["hits"][0]
    assert result.payload["query_response_id"] == 42
    assert entry["document_name"] == "doc.pdf"
    assert entry["page_number"] == 12
    assert entry["score"] == 0.83
    assert entry["text_id"] == 112
    assert entry["has_context"] is True
    assert "left_context" not in entry
    assert "right_context" not in entry
    assert "structured_results" not in result.payload


def test_project_search_text_block_is_readable() -> None:
    body = search_body(hit(text="Remote work is allowed."))
    result = project_search(search_response(body), config(), "alpha")
    assert "[1] doc.pdf, p.12, score 0.83" in result.text
    assert "Remote work is allowed." in result.text
    assert "query_response_id` 42" in result.text


def test_project_search_drops_hits_over_the_budget() -> None:
    hits = [hit(text="x" * 600) for _ in range(5)]
    body = search_body(*hits)
    result = project_search(
        search_response(body),
        config(SSE_MCP_MAX_CHARS_PER_HIT="700", SSE_MCP_TOTAL_CHAR_BUDGET="1500"),
        "alpha",
    )
    assert result.payload["total"] == 5
    assert result.payload["returned"] == 1
    assert result.payload["dropped_hits"] == 4
    assert result.payload["truncated"] is True
    assert "Dropped 4 hit(s)" in result.text


def test_tiny_budget_preserves_the_query_handle_not_an_oversized_hit() -> None:
    body = search_body(hit(text="y" * 5000), hit())
    cfg = config(SSE_MCP_TOTAL_CHAR_BUDGET="100")
    result = finalize_result(
        project_search(search_response(body), cfg, "alpha"), cfg
    )
    assert result.payload["query_response_id"] == 42
    assert result.payload.get("returned", 0) == 0
    assert not result.payload.get("hits")


def test_project_search_without_hits_is_not_an_error() -> None:
    result = project_search(search_response(search_body()), config(), "alpha")
    assert result.payload["total"] == 0
    assert "No hit" in result.text
    assert result.payload["hits"] == []


def test_project_search_verbose_adds_the_stats() -> None:
    body = search_body(hit())
    quiet = project_search(search_response(body), config(), "alpha").payload
    loud = project_search(
        search_response(body), config(SSE_MCP_VERBOSE="1"), "alpha"
    ).payload
    assert "stats" not in quiet
    assert loud["stats"] == {"total": 1}
    assert loud["template_prompts"] == ["prompt"]


def test_project_search_of_several_collections() -> None:
    body = search_body(
        hit(collection_name="alpha", collection_display_name="Alpha"),
        hit(collection_name="beta", collection_display_name="Beta"),
    )
    response = search_response(body)
    response.collection_names = ["alpha", "beta"]
    result = project_search(response, config(), ["alpha", "beta"])
    assert result.payload["collection"] == ["alpha", "beta"]
    assert "[Alpha]" in result.text


# --- answer and history -------------------------------------------------------
def test_project_answer_keeps_the_citations() -> None:
    answer = Answer.from_api(answer_body())
    result = project_answer(answer, 42)
    assert result.payload["response_id"] == 99
    assert result.payload["citations"] == [{"document_name": "doc.pdf", "page": 12}]
    assert "1 citation(s)" in result.text
    assert "generated in 1.2s" in result.text


def test_project_history() -> None:
    body = history_body(history_entry(42), history_entry(43, query="second"))
    entries = [SearchHistory.from_api(entry) for entry in body["history"]]
    result = project_history(entries, config())
    assert result.payload["total"] == 2
    assert "[42] 'q' in `alpha`" in result.text
    assert result.payload["history"][0]["answers"][0]["rate_value"] == 4


def test_project_history_is_capped() -> None:
    body = history_body(*[history_entry(index) for index in range(30)])
    entries = [SearchHistory.from_api(entry) for entry in body["history"]]
    result = project_history(entries, config(SSE_MCP_MAX_HISTORY_ENTRIES="5"))
    assert result.payload["total"] == 5
    assert result.payload["reported"] == 30
    assert "25 more allowed entries" in result.text
    assert result.payload["next_offset"] == 5


def test_project_search_detail() -> None:
    entry = SearchHistory.from_api(history_entry())
    result = project_search_detail(entry, config())
    assert result.payload["query_response_id"] == 42
    assert result.payload["total_hits"] == 1
    assert "An answer." in result.text
