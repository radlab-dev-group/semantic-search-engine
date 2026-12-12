"""Completion tests of the multi-collection search plan.

The endpoint tests use mocks for Milvus/PostgreSQL; the aggregation and RAG
helpers are exercised on plain dictionaries.  Together they cover the parts
which the first implementation left unfinished: single-collection provenance
in the database, ``collection_names`` without the legacy field, global score
cutoff, rank mass of the merged stats and collection-aware RAG prompts.
"""

from unittest.mock import MagicMock, patch

import pytest
from django.test import TestCase

from sse_api.core.validation import collection_names
from sse_api.engine.api import SearchWithOptions
from sse_api.engine.controllers.models_logic import generative
from sse_api.engine.core.multi_collection import (
    aggregate_results,
    annotate_results,
    dedupe_collection_names,
    document_label,
    shared_search_options,
)
from sse_api.engine.core.search_engine import (
    convert_search_results_to_doc2answer,
    convert_search_results_to_enumerated_documents,
    get_accumulated_docs_by_rank_perc,
)
from sse_api.tests.input_support import EndpointInputMixin


def make_collection(name: str, display: str) -> MagicMock:
    coll = MagicMock()
    coll.name = name
    coll.display_name = display
    coll.apply_search_defaults.side_effect = lambda options: dict(options)
    return coll


def one_collection_results(score: float = 0.8, doc: str = "doc.pdf") -> dict:
    return {
        "query": "pytanie",
        "score_scale": "cosine",
        "stats": {
            doc: {"score_weighted": score, "score_weighted_scaled": 1.0, "hits": 2}
        },
        "detailed_results": {
            "0": {
                "score": score,
                "document_name": doc,
                "text_str": "fragment",
                "page_number": 1,
                "text_number": 1,
            }
        },
    }


# --------------------------------------------------------------------------- #
# Pure aggregation helpers
# --------------------------------------------------------------------------- #


def test_collection_names_validator_accepts_json_list_and_single_name():
    assert collection_names('["a", "b"]') == ["a", "b"]
    assert collection_names(["a", " a "]) == ["a", "a"]
    assert collection_names("a") == ["a"]
    assert collection_names(None) is None
    with pytest.raises(ValueError):
        collection_names('{"name": "a"}')
    with pytest.raises(ValueError):
        collection_names(["a", 7])


def test_dedupe_preserves_order():
    assert dedupe_collection_names([" b ", "a", "b", "", None, "a"]) == [
        "b",
        "a",
    ]


def test_annotation_keeps_single_collection_document_names():
    coll = make_collection("col_a", "Kolekcja A")
    annotated = annotate_results(one_collection_results(), coll)
    hit = annotated["detailed_results"]["0"]
    assert hit["document_name"] == "doc.pdf"
    assert hit["original_document_name"] == "doc.pdf"
    assert hit["collection_name"] == "col_a"
    assert hit["collection_display_name"] == "Kolekcja A"
    assert list(annotated["stats"]) == ["doc.pdf"]


def test_annotation_disambiguates_the_same_document_in_two_collections():
    coll = make_collection("col_b", "Kolekcja B")
    annotated = annotate_results(
        one_collection_results(), coll, rename_document=True
    )
    assert annotated["detailed_results"]["0"]["document_name"] == (
        "[Kolekcja B] doc.pdf"
    )
    assert "[Kolekcja B] doc.pdf" in annotated["stats"]
    assert annotated["stats"]["[Kolekcja B] doc.pdf"][
        "original_document_name"
    ] == "doc.pdf"


def test_shared_options_drop_filters_of_one_collection():
    options = {
        "max_results": 4,
        "hybrid_search": True,
        "categories": ["A"],
        "documents": ["doc.pdf"],
        "relative_paths": ["x"],
        "templates": [1],
        "metadata_filters": [{"operator": "eq", "field": {"x": 1}}],
        "keywords": ["timeout"],
    }
    shared = shared_search_options(options)
    assert shared == {
        "max_results": 4,
        "hybrid_search": True,
        "keywords": ["timeout"],
    }


def test_global_limit_cuts_and_rescales_even_with_zero_scores():
    detailed = [
        {"document_name": "[A] a.pdf", "score": "0.90", "collection_name": "a"},
        {"document_name": "[B] b.pdf", "score": 0.75, "collection_name": "b"},
        {"document_name": "[A] c.pdf", "score": None, "collection_name": "a"},
    ]
    stats = {
        "[A] a.pdf": {"score_weighted": 0.0},
        "[B] b.pdf": {"score_weighted": 0.0},
        "[A] c.pdf": {"score_weighted": 0.0},
    }
    items, merged_stats = aggregate_results(
        detailed, stats, mode="global_limit", max_results=2
    )
    assert [item["document_name"] for item in items] == [
        "[A] a.pdf",
        "[B] b.pdf",
    ]
    assert set(merged_stats) == {"[A] a.pdf", "[B] b.pdf"}
    assert all("score_weighted_scaled" in row for row in merged_stats.values())
    assert sum(row["score_weighted_scaled"] for row in merged_stats.values()) == (
        pytest.approx(1.0)
    )
    assert set(get_accumulated_docs_by_rank_perc({"stats": merged_stats}, 100)) == {
        "[A] a.pdf",
        "[B] b.pdf",
    }


def test_global_limit_prefers_normalized_scores_across_incomparable_raw_scales():
    """A cosine-scale collection must not drown an RRF-scale one in the cut.

    Both retrieval stages normalize their hits onto ``[0, 1]`` as
    ``score_normalized``; the raw ``score`` is not comparable between
    scales, so ranking the global cut by it kept the single collection
    with the highest raw values (the deployed report: chat answered from
    the first collection only).
    """
    detailed = [
        {"document_name": "[A] a1.pdf", "score": 0.81, "score_normalized": 0.905, "collection_name": "a"},
        {"document_name": "[A] a2.pdf", "score": 0.80, "score_normalized": 0.900, "collection_name": "a"},
        {"document_name": "[A] a3.pdf", "score": 0.79, "score_normalized": 0.895, "collection_name": "a"},
        {"document_name": "[B] b1.pdf", "score": 0.033, "score_normalized": 0.990, "collection_name": "b"},
        {"document_name": "[B] b2.pdf", "score": 0.032, "score_normalized": 0.960, "collection_name": "b"},
    ]
    stats = {
        item["document_name"]: {"score_weighted": item["score_normalized"]}
        for item in detailed
    }
    items, merged_stats = aggregate_results(
        detailed, stats, mode="global_limit", max_results=4
    )
    names = [item["document_name"] for item in items]
    assert "[B] b1.pdf" in names
    assert "[B] b2.pdf" in names
    assert names[0] == "[B] b1.pdf"
    assert set(merged_stats) == set(names)


def test_global_limit_falls_back_to_raw_score_without_normalized_scores():
    detailed = [
        {"document_name": "[A] a.pdf", "score": 0.9, "collection_name": "a"},
        {"document_name": "[B] b.pdf", "score": 0.1, "collection_name": "b"},
    ]
    items, _ = aggregate_results(
        detailed, {}, mode="global_limit", max_results=1
    )
    assert [item["document_name"] for item in items] == ["[A] a.pdf"]


def test_global_limit_keeps_per_collection_order_with_normalized_scores():
    detailed = [
        {"document_name": "[A] low.pdf", "score": 0.99, "score_normalized": 0.01, "collection_name": "a"},
        {"document_name": "[A] high.pdf", "score": 0.10, "score_normalized": 0.99, "collection_name": "a"},
        {"document_name": "[B] mid.pdf", "score": 50.0, "score_normalized": 0.50, "collection_name": "b"},
    ]
    items, _ = aggregate_results(
        detailed, {}, mode="global_limit", max_results=2
    )
    assert [item["document_name"] for item in items] == [
        "[A] high.pdf",
        "[B] mid.pdf",
    ]


def test_global_limit_can_rank_by_a_separate_rerank_score():
    detailed = [
        {
            "document_name": "[A] a.pdf",
            "rerank_score": 0.22,
            "collection_name": "a",
        },
        {
            "document_name": "[B] b.pdf",
            "rerank_score": "0.91",
            "collection_name": "b",
        },
    ]
    items, stats = aggregate_results(
        detailed, {}, mode="global_limit", max_results=1
    )
    assert [item["document_name"] for item in items] == ["[B] b.pdf"]
    assert stats["[B] b.pdf"]["score_weighted"] == pytest.approx(0.91)


def test_aggregate_adds_stats_for_chunks_without_document_statistics():
    detailed = [
        {
            "document_name": "[A] orphan.pdf",
            "original_document_name": "orphan.pdf",
            "collection_name": "a",
            "collection_display_name": "Kolekcja A",
            "score": 0.4,
        }
    ]
    items, stats = aggregate_results(
        detailed, {}, mode="per_collection", max_results=5
    )
    assert len(items) == 1
    assert stats["[A] orphan.pdf"]["score_weighted_scaled"] == pytest.approx(1.0)
    assert stats["[A] orphan.pdf"]["collection_name"] == "a"


def test_document_label():
    assert document_label("HR", "regulamin.pdf") == "[HR] regulamin.pdf"


# --------------------------------------------------------------------------- #
# RAG context / system prompt
# --------------------------------------------------------------------------- #


def test_enumerated_documents_keep_collection_provenance():
    coll = make_collection("col_b", "Kolekcja B")
    annotated = annotate_results(
        one_collection_results(), coll, rename_document=True
    )
    documents = convert_search_results_to_enumerated_documents(
        annotated["detailed_results"]
    )
    assert documents[0]["document_name"] == "[Kolekcja B] doc.pdf"
    assert documents[0]["collection_name"] == "col_b"
    assert documents[0]["collection_display_name"] == "Kolekcja B"
    assert documents[0]["original_document_name"] == "doc.pdf"


def test_doc2answer_keeps_plan_citation_format_in_the_prompt():
    coll = make_collection("col_b", "Kolekcja B")
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=True
    )["detailed_results"]
    answers = convert_search_results_to_doc2answer(fragments, None)
    assert list(answers) == ["[Kolekcja B] doc.pdf"]
    assert answers["[Kolekcja B] doc.pdf"] == [
        "[[Kolekcja: Kolekcja B] doc.pdf]: fragment"
    ]
    # A traditional single-collection result keeps the old text format.
    single = convert_search_results_to_doc2answer(
        one_collection_results()["detailed_results"], None
    )
    assert single == {"doc.pdf": ["fragment"]}


def test_legacy_multi_collection_answer_gets_citation_instruction(monkeypatch):
    from llm_router_lib.data_models.response import GenerativeAnswerResponse

    monkeypatch.setenv("LLM_ROUTER_API", "http://router.example.com")
    coll = make_collection("col_b", "Kolekcja B")
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=True
    )["detailed_results"]
    client = MagicMock()
    client.return_value.generative_answer.return_value = GenerativeAnswerResponse(
        response="Odpowiedź [[Kolekcja B] doc.pdf]", generation_time=0.2
    )
    controller = object.__new__(generative.GenerativeModelControllerApi)
    controller.models_config = MagicMock()
    metadata = {}
    with patch.dict(generative.__dict__, {"LLMRouterClient": client}):
        answer, _ = controller.generative_answer_local_api_model(
            question_str="pytanie",
            search_results=fragments,
            qa_gen_model="test-model",
            system_prompt="Bądź zwięzły",
            response_metadata=metadata,
        )
    payload = client.return_value.generative_answer.call_args.kwargs["payload"]
    assert "Bądź zwięzły" in payload.system_prompt
    assert "[1]" in payload.system_prompt
    assert "[[Kolekcja: HR]" not in payload.system_prompt
    assert answer.startswith("Odpowiedź")
    assert metadata["citations"][0]["collection_name"] == "col_b"
    assert metadata["citations"][0]["document_name"] == "[Kolekcja B] doc.pdf"


def test_single_collection_prompt_is_unchanged(monkeypatch):
    from llm_router_lib.data_models.response import GenerativeAnswerResponse

    monkeypatch.setenv("LLM_ROUTER_API", "http://router.example.com")
    coll = make_collection("col_a", "Kolekcja A")
    # Even the annotated single-collection response must not get the
    # multi-collection citation instruction.
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=False
    )["detailed_results"]
    client = MagicMock()
    client.return_value.generative_answer.return_value = GenerativeAnswerResponse(
        response="Odpowiedź", generation_time=0.2
    )
    controller = object.__new__(generative.GenerativeModelControllerApi)
    controller.models_config = MagicMock()
    with patch.dict(generative.__dict__, {"LLMRouterClient": client}):
        controller.generative_answer_local_api_model(
            question_str="pytanie",
            search_results=fragments,
            qa_gen_model="test-model",
            system_prompt="Bądź zwięzły",
        )
    payload = client.return_value.generative_answer.call_args.kwargs["payload"]
    assert payload.system_prompt == "Bądź zwięzły"


def test_enumerated_multi_collection_prompt_uses_numbered_references(monkeypatch):
    from llm_router_lib.data_models.response import GenerativeAnswerResponse

    monkeypatch.setenv("LLM_ROUTER_API", "http://router.example.com")
    coll = make_collection("col_b", "Kolekcja B")
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=True
    )["detailed_results"]
    client = MagicMock()
    client.return_value.generative_answer_with_citations.return_value = (
        GenerativeAnswerResponse(
            response="Odpowiedź [1]", generation_time=0.2, citations=[]
        )
    )
    controller = object.__new__(generative.GenerativeModelControllerApi)
    controller.models_config = MagicMock()
    metadata = {}
    with patch.dict(generative.__dict__, {"LLMRouterClient": client}):
        controller.generative_answer_local_api_model(
            question_str="pytanie",
            search_results=fragments,
            qa_gen_model="test-model",
            system_prompt="Bądź zwięzły",
            system_prompt_with_enumerated_documents=True,
            response_metadata=metadata,
        )
    payload = (
        client.return_value.generative_answer_with_citations.call_args.kwargs[
            "payload"
        ]
    )
    assert payload.system_prompt_with_enumerated_documents is True
    assert "[1]" in payload.system_prompt
    assert "Kolekcja: HR" not in payload.system_prompt
    assert metadata["citations"][0]["n"] == 1
    assert metadata["citations"][0]["collection_name"] == "col_b"


def test_multi_collection_response_forces_numbered_rag_mode():
    coll = make_collection("col_b", "Kolekcja B")
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=True
    )["detailed_results"]
    user_response = generative.UserQueryResponse()
    user_response.detailed_results_json = fragments
    controller = object.__new__(generative.GenerativeModelController)
    controller.store_to_db = False
    captured = {}

    def generate(**kwargs):
        captured.update(kwargs)
        return "Odpowiedź [1]", 0.1

    controller.generative_answer_for_response_from_api = MagicMock(
        side_effect=generate
    )
    answer = controller.generative_answer_for_response(
        user_response=user_response,
        query_instruction="",
        query_options={
            "generative_model": "test-model",
            "percentage_rank_mass": 100,
            "use_doc_names_in_response": False,
            "system_prompt_with_enumerated_documents": False,
        },
    )
    assert captured["system_prompt_with_enumerated_documents"] is True
    assert answer.generated_answer == "Odpowiedź [1]"


def test_single_collection_response_does_not_force_numbered_rag_mode():
    coll = make_collection("col_a", "Kolekcja A")
    fragments = annotate_results(
        one_collection_results(), coll, rename_document=False
    )["detailed_results"]
    user_response = generative.UserQueryResponse()
    user_response.detailed_results_json = fragments
    controller = object.__new__(generative.GenerativeModelController)
    controller.store_to_db = False
    captured = {}

    def generate(**kwargs):
        captured.update(kwargs)
        return "Odpowiedź", 0.1

    controller.generative_answer_for_response_from_api = MagicMock(
        side_effect=generate
    )
    controller.generative_answer_for_response(
        user_response=user_response,
        query_instruction="",
        query_options={
            "generative_model": "test-model",
            "percentage_rank_mass": 100,
            "use_doc_names_in_response": False,
        },
    )
    assert captured["system_prompt_with_enumerated_documents"] is False


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #


class MultiCollectionCompletionTests(EndpointInputMixin, TestCase):
    def test_collection_names_alone_is_enough(self):
        coll = make_collection("col_a", "Kolekcja A")
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                return_value=coll,
            ) as lookup,
            patch(
                "sse_api.engine.api.SearchQueryController.new_query",
                return_value={"results": {}, "query_response_id": 1},
            ) as new_query,
        ):
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_names": '["col_a"]',
                    "query_str": "pytanie",
                    "options": {},
                },
            )
        self.assertTrue(response.data["status"])
        lookup.assert_called_once()
        self.assertTrue(new_query.call_args.kwargs["annotate_collection"])
        self.assertEqual(
            new_query.call_args.kwargs["search_options_dict"]["collection_names"],
            ["col_a"],
        )

    def test_invalid_multi_collection_mode_is_rejected(self):
        with patch(
            "sse_api.engine.api.SearchQueryController.new_query"
        ) as new_query:
            for payload in (
                {"options": {"multi_collection_mode": "top_k"}},
                {"multi_collection_mode": "top_k", "options": {}},
            ):
                with self.subTest(payload=payload):
                    self.assert_denial(
                        self.invoke(
                            SearchWithOptions,
                            {
                                "collection_name": "col_a",
                                "query_str": "pytanie",
                                **payload,
                            },
                        )
                    )
            new_query.assert_not_called()

    def test_duplicate_names_do_not_run_the_same_search_twice(self):
        coll = make_collection("col_a", "Kolekcja A")
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                return_value=coll,
            ) as lookup,
            patch(
                "sse_api.engine.api.SearchQueryController.new_query",
                return_value={"results": {}, "query_response_id": 1},
            ) as new_query,
        ):
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_name": "col_a",
                    "collection_names": '["col_a", "col_a"]',
                    "query_str": "pytanie",
                    "options": {},
                },
            )
        self.assertTrue(response.data["status"])
        lookup.assert_called_once()
        new_query.assert_called_once()

    def test_single_collection_provenance_is_persisted(self):
        coll = make_collection("col_a", "Kolekcja A")
        sem = MagicMock()
        sem.search_with_options.return_value = (
            one_collection_results(),
            [],
            [],
        )
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                return_value=coll,
            ),
            patch(
                "sse_api.engine.controllers.search.query.DBSemanticSearchController.prepare_controller_for_collection",
                return_value=sem,
            ),
            patch("sse_api.engine.models.UserQuery.objects.create") as uq,
            patch(
                "sse_api.engine.models.UserQueryResponse.objects.create"
            ) as uqr,
        ):
            uq.return_value = MagicMock()
            uqr.return_value = MagicMock(pk=11)
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_name": "col_a",
                    "query_str": "pytanie",
                    "options": {},
                },
            )
        self.assertTrue(response.data["status"])
        persisted = uqr.call_args.kwargs["detailed_results_json"]["0"]
        self.assertEqual(persisted["document_name"], "doc.pdf")
        self.assertEqual(persisted["collection_name"], "col_a")
        self.assertEqual(persisted["collection_display_name"], "Kolekcja A")
        self.assertEqual(
            uqr.call_args.kwargs["general_stats_json"]["doc.pdf"][
                "collection_display_name"
            ],
            "Kolekcja A",
        )

    def test_multi_collection_applies_flat_scoped_filters_per_collection(self):
        col_a = make_collection("col_a", "Kolekcja A")
        col_b = make_collection("col_b", "Kolekcja B")
        calls = []

        def search_with_options(**kwargs):
            calls.append(kwargs)
            coll = kwargs["collection"]
            return (
                one_collection_results(doc=f"{coll.name}.pdf"),
                [],
                [],
            )

        sem = MagicMock()
        sem.search_with_options.side_effect = search_with_options
        lookup = lambda collection_name, created_by: {  # noqa: E731
            "col_a": col_a,
            "col_b": col_b,
        }.get(collection_name)
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                side_effect=lookup,
            ),
            patch(
                "sse_api.engine.controllers.search.query.DBSemanticSearchController.prepare_controller_for_collection",
                return_value=sem,
            ),
            patch("sse_api.engine.models.UserQuery.objects.create") as uq,
            patch(
                "sse_api.engine.models.UserQueryResponse.objects.create"
            ) as uqr,
        ):
            uq.return_value = MagicMock()
            uqr.return_value = MagicMock(pk=12)
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_name": "col_a",
                    "collection_names": '["col_a", "col_b"]',
                    "query_str": "pytanie",
                    "options": {
                        "max_results": 2,
                        "categories": ["A"],
                        "documents": ["col_a.pdf"],
                        "templates": [3],
                        "multi_collection_mode": "per_collection",
                    },
                },
            )
        self.assertTrue(response.data["status"])
        self.assertEqual(len(calls), 2)
        for call in calls:
            params = call["search_params"]
            # Flat scope filters apply to every collection (each collection
            # is limited to its own documents in those categories); they
            # are no longer dropped for multi-collection searches.
            self.assertEqual(params["categories"], ["A"])
            self.assertEqual(params["documents"], ["col_a.pdf"])
            self.assertEqual(params["templates"], [3])
            self.assertEqual(params["max_results"], 2)
        body = response.data["body"]
        self.assertEqual(len(body["results"]["detailed_results"]), 2)
        self.assertEqual(
            uq.call_args.kwargs["query_options"]["collection_names"],
            ["col_a", "col_b"],
        )
        self.assertEqual(
            uq.call_args.kwargs["query_options"]["multi_collection_mode"],
            "per_collection",
        )

    def test_profiles_of_all_collections_are_merged_and_categories_stay_per_collection(
        self,
    ):
        col_a = make_collection("col_a", "Kolekcja A")
        col_a.default_search_options.return_value = {
            "max_results": 3,
            "rerank_results": True,
            "min_similarity": 0.7,
        }
        col_b = make_collection("col_b", "Kolekcja B")
        col_b.default_search_options.return_value = {
            "max_results": 6,
            "min_similarity": 0.4,
        }
        calls = []

        def search_with_options(**kwargs):
            calls.append(kwargs)
            coll = kwargs["collection"]
            return (
                one_collection_results(doc=f"{coll.name}.pdf"),
                [],
                [],
            )

        sem = MagicMock()
        sem.search_with_options.side_effect = search_with_options
        lookup = lambda collection_name, created_by: {  # noqa: E731
            "col_a": col_a,
            "col_b": col_b,
        }.get(collection_name)
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                side_effect=lookup,
            ),
            patch(
                "sse_api.engine.controllers.search.query.DBSemanticSearchController.prepare_controller_for_collection",
                return_value=sem,
            ),
            patch("sse_api.engine.models.UserQuery.objects.create") as uq,
            patch(
                "sse_api.engine.models.UserQueryResponse.objects.create"
            ) as uqr,
        ):
            uq.return_value = MagicMock()
            uqr.return_value = MagicMock(pk=14)
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_names": '["col_a", "col_b"]',
                    "query_str": "pytanie",
                    "options": {
                        "multi_collection_mode": "per_collection",
                        "collection_search_options": {
                            "col_a": {"categories": ["Sport"]},
                            "col_b": {"categories": ["Rozrywka"]},
                        },
                    },
                },
            )
        self.assertTrue(response.data["status"])
        params = {
            call["collection"].name: call["search_params"] for call in calls
        }
        self.assertEqual(set(params), {"col_a", "col_b"})
        for name in ("col_a", "col_b"):
            # The same merged tuning for both: the larger max_results, the
            # reranking switched on by col_a, the permissive cutoff of col_b.
            self.assertEqual(params[name]["max_results"], 6)
            self.assertIs(params[name]["rerank_results"], True)
            self.assertEqual(params[name]["min_similarity"], 0.4)
            self.assertNotIn("collection_search_options", params[name])
        # The categories limit only their own collection.
        self.assertEqual(params["col_a"]["categories"], ["Sport"])
        self.assertEqual(params["col_b"]["categories"], ["Rozrywka"])
        merged = uq.call_args.kwargs["query_options"]["merged_search_options"]
        self.assertEqual(merged["max_results"], 6)
        self.assertNotIn("categories", merged)

    def test_global_limit_uses_numeric_string_scores_and_persists_stats(self):
        col_a = make_collection("col_a", "Kolekcja A")
        col_b = make_collection("col_b", "Kolekcja B")

        def search_with_options(**kwargs):
            coll = kwargs["collection"]
            results = one_collection_results(
                score=0.51 if coll.name == "col_a" else 0.99,
                doc=f"{coll.name}.pdf",
            )
            results["detailed_results"]["0"]["score"] = (
                "0.51" if coll.name == "col_a" else "0.99"
            )
            return results, [], []

        sem = MagicMock()
        sem.search_with_options.side_effect = search_with_options
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                side_effect=lambda collection_name, created_by: {
                    "col_a": col_a,
                    "col_b": col_b,
                }.get(collection_name),
            ),
            patch(
                "sse_api.engine.controllers.search.query.DBSemanticSearchController.prepare_controller_for_collection",
                return_value=sem,
            ),
            patch("sse_api.engine.models.UserQuery.objects.create") as uq,
            patch(
                "sse_api.engine.models.UserQueryResponse.objects.create"
            ) as uqr,
        ):
            uq.return_value = MagicMock()
            uqr.return_value = MagicMock(pk=13)
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_names": '["col_a", "col_b"]',
                    "query_str": "pytanie",
                    "options": {
                        "max_results": 1,
                        "multi_collection_mode": "global_limit",
                    },
                },
            )
        self.assertTrue(response.data["status"])
        detailed = response.data["body"]["results"]["detailed_results"]
        self.assertEqual(len(detailed), 1)
        self.assertEqual(detailed["0"]["collection_name"], "col_b")
        self.assertEqual(detailed["0"]["document_name"], "[Kolekcja B] col_b.pdf")
        stats = uqr.call_args.kwargs["general_stats_json"]
        self.assertEqual(len(stats), 1)
        self.assertIn("score_weighted_scaled", next(iter(stats.values())))

    def _results_of_two_collections(self, options):
        """The ``results`` of one search over ``col_a`` and ``col_b``."""
        collections = {
            "col_a": make_collection("col_a", "Kolekcja A"),
            "col_b": make_collection("col_b", "Kolekcja B"),
        }
        sem = MagicMock()
        sem.search_with_options.side_effect = lambda **kwargs: (
            one_collection_results(doc=f"{kwargs['collection'].name}.pdf"),
            [],
            [],
        )
        with (
            patch(
                "sse_api.engine.api.RelationalDBController.get_collection",
                side_effect=lambda collection_name, created_by: collections.get(
                    collection_name
                ),
            ),
            patch(
                "sse_api.engine.controllers.search.query.DBSemanticSearchController."
                "prepare_controller_for_collection",
                return_value=sem,
            ),
            patch("sse_api.engine.models.UserQuery.objects.create"),
            patch("sse_api.engine.models.UserQueryResponse.objects.create") as uqr,
        ):
            uqr.return_value = MagicMock(pk=17)
            response = self.invoke(
                SearchWithOptions,
                {
                    "collection_names": '["col_a", "col_b"]',
                    "query_str": "pytanie",
                    "options": options,
                },
            )
        self.assertTrue(response.data["status"])
        return response.data["body"]["results"]

    def test_the_answer_reports_the_collections_it_searched(self):
        results = self._results_of_two_collections(
            {"multi_collection_mode": "per_collection"}
        )
        self.assertEqual(results["collection_names"], ["col_a", "col_b"])
        self.assertEqual(results["multi_collection_mode"], "per_collection")

    def test_the_answer_reports_the_default_mode_as_well(self):
        results = self._results_of_two_collections({})
        self.assertEqual(results["collection_names"], ["col_a", "col_b"])
        self.assertEqual(results["multi_collection_mode"], "global_limit")
