"""
test_tools.py
-------------

Every tool, called through the server against a fake API: which endpoint it
reaches, with which arguments, and what comes back.

The request *shape* is asserted as much as the payload, because that is the
half which silently breaks: ``options`` has to travel as a JSON string, a
multi-collection search as ``collection_names`` rather than ``collection_name``,
and a generation call has to carry both mandatory options.
"""

from __future__ import annotations

import json

import pytest
from sse_lib import SSEAPIError
from mcp.server.mcpserver.exceptions import ToolError

from support import (  # noqa: E402 - the tests directory is on sys.path
    answer_body,
    api_error,
    build_harness,
    collections_body,
    document_content_body,
    documents_body,
    hit,
    history_body,
    history_entry,
    login,
    ok,
    search_body,
)


def test_list_collections(harness) -> None:
    harness.session.routes["collections"] = ok(collections_body("alpha", "beta"))
    result = harness.call("list_collections")
    assert harness.last.endpoint == "collections"
    assert harness.last.method == "GET"
    assert result.structured_content["total"] == 2
    assert "alpha" in result.content[0].text


def test_list_documents_asks_for_the_identifiers(harness) -> None:
    harness.session.routes["documents"] = ok(documents_body("a.pdf", "b.pdf"))
    result = harness.call("list_documents", {"collection": "alpha"})
    assert harness.last.endpoint == "documents"
    assert harness.last.params["collection_name"] == "alpha"
    assert harness.last.params["with_disabled"] == "true"
    assert result.structured_content["documents"][0]["document_id"] == 0


def test_list_categories(harness) -> None:
    harness.session.routes["categories"] = ok({"categories": ["rules"]})
    result = harness.call("list_categories", {"collection": "alpha"})
    assert harness.last.params["collection_name"] == "alpha"
    assert result.structured_content["categories"] == ["rules"]


def test_get_document_content_by_name(harness) -> None:
    harness.session.routes["document_content"] = ok(document_content_body())
    result = harness.call(
        "get_document_content", {"collection": "alpha", "document": "doc.pdf"}
    )
    assert harness.last.params["document_name"] == "doc.pdf"
    assert result.structured_content["document_name"] == "doc.pdf"
    assert "from_page=3" in result.content[0].text


def test_get_document_content_by_text_id(harness) -> None:
    harness.session.routes["document_content"] = ok(document_content_body())
    harness.call("get_document_content", {"collection": "alpha", "text_id": 112})
    assert harness.last.params["text_id"] == 112
    assert "document_name" not in harness.last.params


def test_get_document_content_without_an_identifier(harness) -> None:
    with pytest.raises(ToolError) as caught:
        harness.call("get_document_content", {"collection": "alpha"})
    assert "list_documents" in str(caught.value)
    assert harness.calls == []


def test_search_sends_one_collection_and_json_options(harness) -> None:
    harness.session.routes["search_with_options"] = ok(
        search_body(hit(), query_response_id=7)
    )
    result = harness.call(
        "search",
        {"query": "remote work", "collection": "alpha", "max_results": 3},
    )
    call = harness.last
    assert call.endpoint == "search_with_options"
    assert call.method == "POST"
    assert call.json["query_str"] == "remote work"
    assert call.json["collection_name"] == "alpha"
    assert "collection_names" not in call.json
    # The view calls json.loads() on this field: it has to be a string.
    assert isinstance(call.json["options"], str)
    assert call.options == {"max_results": 3}
    assert result.structured_content["query_response_id"] == 7


def test_search_caps_max_results(harness) -> None:
    harness.session.routes["search_with_options"] = ok(search_body(hit()))
    harness.call("search", {"query": "q", "collection": "alpha", "max_results": 99})
    assert harness.last.options["max_results"] == 8


def test_search_sends_only_the_options_it_was_given(harness) -> None:
    harness.session.routes["search_with_options"] = ok(search_body(hit()))
    harness.call(
        "search",
        {
            "query": "q",
            "collection": "alpha",
            "hybrid_search": True,
            "categories": ["rules"],
            "documents": [],
            "min_similarity": 0.4,
        },
    )
    assert harness.last.options == {
        "max_results": 8,
        "hybrid_search": True,
        "categories": ["rules"],
        "min_similarity": 0.4,
    }


def test_search_of_several_collections(harness) -> None:
    harness.session.routes["search_with_options"] = ok(
        search_body(hit(collection_name="alpha"), hit(collection_name="beta"))
    )
    result = harness.call(
        "search",
        {
            "query": "q",
            "collections": ["alpha", "beta"],
            "multi_collection_mode": "per_collection",
        },
    )
    assert harness.last.json["collection_names"] == ["alpha", "beta"]
    assert harness.last.json["multi_collection_mode"] == "per_collection"
    assert "collection_name" not in harness.last.json
    assert result.structured_content["collection"] == ["alpha", "beta"]


def test_search_reports_the_collections_it_searched(harness) -> None:
    harness.session.routes["search_with_options"] = ok(
        search_body(
            hit(collection_name="alpha"),
            hit(collection_name="beta"),
            collection_names=["alpha", "beta"],
            multi_collection_mode="per_collection",
        )
    )
    result = harness.call(
        "search",
        {"query": "q", "collections": ["alpha", "beta"]},
    )
    payload = result.structured_content
    # What the server searched has to be readable back: without it a merged
    # answer looks like the answer of a single collection.
    assert payload["collection_names"] == ["alpha", "beta"]
    assert payload["multi_collection_mode"] == "per_collection"
    assert "collections: alpha, beta" in result.content[0].text


def test_a_single_collection_search_reports_nothing_extra(harness) -> None:
    harness.session.routes["search_with_options"] = ok(search_body(hit()))
    result = harness.call("search", {"query": "q", "collection": "alpha"})
    assert result.structured_content["collection_names"] == []
    assert result.structured_content["multi_collection_mode"] is None


def test_search_falls_back_to_the_default_collection() -> None:
    harness = build_harness(
        routes={"search_with_options": ok(search_body(hit()))},
        env={"SSE_MCP_DEFAULT_COLLECTION": "alpha"},
    )
    harness.call("search", {"query": "q"})
    assert harness.last.json["collection_name"] == "alpha"


def test_search_without_a_collection_and_without_a_default(harness) -> None:
    with pytest.raises(ToolError) as caught:
        harness.call("search", {"query": "q"})
    assert "list_collections" in str(caught.value)


def test_search_takes_no_language_from_the_question(harness) -> None:
    harness.session.routes["search_with_options"] = ok(search_body(hit()))
    harness.call("search", {"query": "zasady pisania", "collection": "alpha"})
    # The engine detects the language of the question and would scope both
    # legs by it, so the search has to ask it to leave the language alone.
    assert harness.last.json["ignore_question_lang_detect"] is True


def test_search_of_several_collections_takes_no_language(harness) -> None:
    harness.session.routes["search_with_options"] = ok(search_body(hit()))
    harness.call("search", {"query": "q", "collections": ["alpha", "beta"]})
    assert harness.last.json["ignore_question_lang_detect"] is True


def test_search_can_be_told_to_detect_the_language() -> None:
    harness = build_harness(
        routes={"search_with_options": ok(search_body(hit()))},
        env={"SSE_MCP_IGNORE_QUESTION_LANG_DETECT": "false"},
    )
    harness.call("search", {"query": "q", "collection": "alpha"})
    # sse_lib sends the field only when it is true; absent means the engine
    # default, which is the detection.
    assert "ignore_question_lang_detect" not in harness.last.json


def test_search_respects_the_allow_list(harness) -> None:
    harness = build_harness(
        routes={"search_with_options": ok(search_body(hit()))},
        env={"SSE_MCP_ALLOW_COLLECTIONS": "beta"},
    )
    with pytest.raises(ToolError) as caught:
        harness.call("search", {"query": "q", "collection": "alpha"})
    assert "SSE_MCP_ALLOW_COLLECTIONS" in str(caught.value)


def test_search_reports_an_invisible_collection(harness) -> None:
    harness.session.routes["search_with_options"] = api_error(
        [
            {
                "message": "Collection access denied",
                "error_code": "COLLECTION_ACCESS_DENIED",
            }
        ]
    )
    with pytest.raises(ToolError) as caught:
        harness.call("search", {"query": "q", "collection": "alpha"})
    assert "`alpha`" in str(caught.value)
    assert "list_collections" in str(caught.value)


def test_rewrite_query() -> None:
    harness = build_harness(
        routes={"rewrite_query": ok({"rewritten_query": "standalone query"})},
        env={"SSE_MCP_DEFAULT_GENERATIVE_MODEL": "model-a"},
    )
    result = harness.call("rewrite_query", {"query": "and its salary?"})
    assert harness.last.json["query_str"] == "and its salary?"
    assert harness.last.json["generative_model"] == "model-a"
    assert harness.last.json["historical_messages"] == []
    assert result.structured_content["rewritten_query"] == "standalone query"


def test_rewrite_query_without_a_model(harness) -> None:
    with pytest.raises(ToolError) as caught:
        harness.call("rewrite_query", {"query": "q"})
    assert "list_generative_models" in str(caught.value)


def test_generate_answer_sends_the_mandatory_options(harness) -> None:
    harness.session.routes["generative_answer"] = ok(answer_body())
    result = harness.call(
        "generate_answer",
        {"query_response_id": 42, "generative_model": "model-b"},
    )
    options = json.loads(harness.last.json["query_options"])
    assert options["generative_model"] == "model-b"
    assert options["percentage_rank_mass"] == 40.0
    assert options["system_prompt_with_enumerated_documents"] is True
    assert result.structured_content["response_id"] == 99
    assert "The answer." in result.content[0].text


def test_generate_answer_falls_back_to_the_collection_default() -> None:
    harness = build_harness(
        routes={
            "get_search_history": ok(history_entry()),
            "collections": ok(collections_body("alpha")),
            "generative_answer": ok(answer_body()),
        }
    )
    harness.call("generate_answer", {"query_response_id": 42})
    options = json.loads(harness.last.json["query_options"])
    assert options["generative_model"] == "model-a"


def test_generate_answer_without_any_model(harness) -> None:
    harness.session.routes["get_search_history"] = ok(
        history_entry(with_answer=False)
    )
    harness.session.routes["collections"] = ok({"collections": []})
    with pytest.raises(ToolError) as caught:
        harness.call("generate_answer", {"query_response_id": 42})
    assert "SSE_MCP_DEFAULT_GENERATIVE_MODEL" in str(caught.value)


def test_list_generative_models(harness) -> None:
    harness.session.routes["generative_models"] = ok({"models": ["model-a"]})
    result = harness.call("list_generative_models")
    assert result.structured_content["models"] == ["model-a"]


def test_list_filter_options(harness) -> None:
    harness.session.routes["filter_options"] = ok({"category": ["rules"]})
    result = harness.call("list_filter_options")
    assert result.structured_content["category"] == ["rules"]
    assert "Metadata fields" in result.content[0].text


def test_list_question_templates(harness) -> None:
    harness.session.routes["question_templates"] = ok({"templates": {"alpha": []}})
    result = harness.call("list_question_templates")
    assert result.structured_content["alpha"] == []


def test_list_embedders_and_rerankers(harness) -> None:
    harness.session.routes["embedders"] = ok(
        {"models": ["e1"], "models_info": [{"name": "e1", "vector_size": 768}]}
    )
    harness.session.routes["rerankers"] = ok(
        {"models": ["r1"], "models_info": [{"name": "r1", "max_model_length": 512}]}
    )
    embedders = harness.call("list_embedders")
    rerankers = harness.call("list_rerankers")
    assert embedders.structured_content["embedders"][0]["vector_size"] == 768
    assert rerankers.structured_content["rerankers"][0]["max_model_length"] == 512


def test_list_search_history(harness) -> None:
    harness.session.routes["search_history"] = ok(
        history_body(history_entry(42), history_entry(43))
    )
    result = harness.call("list_search_history", {"collection": "alpha", "limit": 1})
    assert harness.last.params["collection_name"] == "alpha"
    assert result.structured_content["total"] == 1
    assert result.structured_content["reported"] == 2


def test_list_search_history_of_every_collection(harness) -> None:
    harness.session.routes["search_history"] = ok(history_body(history_entry()))
    harness.call("list_search_history", {})
    assert "collection_name" not in (harness.last.params or {})


def test_a_nonsensical_history_limit_keeps_the_newest(harness) -> None:
    harness.session.routes["search_history"] = ok(
        history_body(history_entry(42), history_entry(43))
    )
    result = harness.call("list_search_history", {"limit": -1})
    assert result.structured_content["total"] == 1
    assert result.structured_content["history"][0]["query_response_id"] == 42


def test_get_search(harness) -> None:
    harness.session.routes["get_search_history"] = ok(history_entry())
    result = harness.call("get_search", {"query_response_id": 42})
    assert harness.last.params["query_response_id"] == 42
    assert result.structured_content["total_hits"] == 1


def test_whoami(harness) -> None:
    harness.session.routes["collections"] = ok(collections_body("alpha"))
    harness.session.routes["organisation_users"] = ok(
        {"users": [{"username": "mcp", "display_name": "MCP", "is_self": True}]}
    )
    harness.session.routes["healthz"] = ok({"status": "ok"})
    result = harness.call("whoami")
    payload = result.structured_content
    assert payload["visible_collection_count"] == 1
    assert payload["display_name"] == "MCP"
    assert payload["health"] == {"status": "ok"}
    assert "Account:" in result.content[0].text


def test_whoami_survives_a_failing_health_endpoint() -> None:
    def handler(method: str, url: str, kwargs: dict) -> object:
        if url.endswith("healthz"):
            raise SSEAPIError([{"message": "no"}], endpoint="healthz")
        if url.endswith("collections"):
            return ok(collections_body("alpha"))
        return ok({"users": []})

    harness = build_harness(handler=handler)
    result = harness.call("whoami")
    assert result.structured_content["health"] is None
    assert "health_error" in result.structured_content


# --- authentication ----------------------------------------------------------
def test_the_first_call_logs_in() -> None:
    harness = build_harness(
        routes={
            "login": login("fresh-token"),
            "collections": ok(collections_body("alpha")),
        },
        env={
            "SSE_API_TOKEN": "",
            "SSE_MCP_USERNAME": "mcp",
            "SSE_MCP_PASSWORD": "secret",
        },
    )
    harness.call("list_collections")
    assert [call.endpoint for call in harness.calls] == ["login", "collections"]
    assert harness.calls[1].headers["Authorization"] == "Token fresh-token"


def test_a_bad_password_is_reported_once() -> None:
    def handler(method: str, url: str, kwargs: dict) -> object:
        return api_error(
            [{"message": "Invalid credentials", "error_code": "INVALID_PARAMS"}]
        )

    harness = build_harness(
        handler=handler,
        env={
            "SSE_API_TOKEN": "",
            "SSE_MCP_USERNAME": "mcp",
            "SSE_MCP_PASSWORD": "wrong",
        },
    )
    with pytest.raises(ToolError) as caught:
        harness.call("list_collections")
    assert "Login as `mcp` failed" in str(caught.value)


def test_no_credentials_at_all() -> None:
    harness = build_harness(env={"SSE_API_TOKEN": ""})
    with pytest.raises(ToolError) as caught:
        harness.call("list_collections")
    assert "SSE_MCP_USERNAME" in str(caught.value)
