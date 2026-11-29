"""Tests of the search-options merging (collections + chat + request).

The rules under test:

- **one collection** -- the collection's profile plus the request options;
  a value sent with the request wins ("collection + options");
- **several collections** -- the settings of *all* collections (profile
  over the global defaults) are merged parameter by parameter and, where
  they differ, the larger (more permissive) value wins: limits and weights
  by ``max``, ``hybrid_search``/``rerank_results`` by OR, ``keywords`` by
  union, with ``min_similarity`` (``min``) and ``lexical_only`` (AND) as
  the two permissive exceptions; the request options go on top;
- **scope filters** (``categories``, ``documents``, ...) never take part in
  that merge: a flat list applies to every collection, while
  ``collection_search_options`` names different filters per collection,
  limiting only that collection's documents;
- a chat message inherits the search settings saved on the chat, and the
  message wins per key it explicitly sends.
"""

import pytest

from sse_api.core.validation import search_options
from sse_api.data.core.constants import GLOBAL_DEFAULT_SEARCH_OPTIONS
from sse_api.data.models import CollectionOfDocuments
from sse_api.engine.core.multi_collection import (
    merge_chat_search_options,
    merge_multi_collection_search_options,
    merge_search_options_max,
    scoped_search_options,
)


def merge(profiles, request=None, chat=None):
    """Multi-collection merge with the engine's global defaults."""
    return merge_multi_collection_search_options(
        profiles,
        request_options=request,
        chat_options=chat,
        defaults=GLOBAL_DEFAULT_SEARCH_OPTIONS,
    )


# --- the peer merge of tuning values -------------------------------------


def test_larger_numeric_values_win():
    merged = merge_search_options_max(
        {"max_results": 10, "rrf_k": 30, "rerank_max_results": 20},
        {"max_results": 50, "rrf_k": 20},
        {"max_results": 5},
    )
    assert merged["max_results"] == 50
    assert merged["rrf_k"] == 30
    assert merged["rerank_max_results"] == 20


def test_boolean_switches_are_merged_by_or():
    merged = merge_search_options_max(
        {"hybrid_search": False, "rerank_results": True},
        {"hybrid_search": True, "rerank_results": False},
    )
    assert merged["hybrid_search"] is True
    assert merged["rerank_results"] is True


def test_lexical_only_is_merged_by_and():
    assert (
        merge_search_options_max({"lexical_only": True}, {"lexical_only": False})[
            "lexical_only"
        ]
        is False
    )
    assert (
        merge_search_options_max({"lexical_only": True}, {"lexical_only": True})[
            "lexical_only"
        ]
        is True
    )


def test_min_similarity_takes_the_permissive_value():
    merged = merge_search_options_max({"min_similarity": 0.9}, {"min_similarity": 0.5})
    assert merged["min_similarity"] == 0.5


def test_keywords_are_unioned_and_none_never_erases():
    merged = merge_search_options_max(
        {"keywords": ["a"], "max_results": 10},
        {"keywords": ["b", "a"], "max_results": None},
        {"keywords": None},
    )
    assert merged["keywords"] == ["a", "b"]
    assert merged["max_results"] == 10


def test_scoped_filters_are_not_part_of_the_tuning_merge():
    merged = merge_search_options_max(
        {"max_results": 10, "categories": ["A"]},
        {"categories": ["B"], "documents": ["x.pdf"]},
    )
    assert merged == {"max_results": 10}


# --- scope filters per collection -----------------------------------------


def test_flat_categories_apply_to_every_collection():
    options = {"categories": ["Sport"], "max_results": 10}
    assert scoped_search_options(options, "col_a") == {"categories": ["Sport"]}
    assert scoped_search_options(options, "col_b") == {"categories": ["Sport"]}


def test_per_collection_categories_limit_only_their_collection():
    options = {
        "categories": ["Wspolna"],
        "collection_search_options": {
            "col_a": {"categories": ["Sport"]},
            "col_b": {"categories": ["Rozrywka"], "documents": ["b.pdf"]},
        },
    }
    assert scoped_search_options(options, "col_a") == {"categories": ["Sport"]}
    assert scoped_search_options(options, "col_b") == {
        "categories": ["Rozrywka"],
        "documents": ["b.pdf"],
    }
    # A collection without an entry keeps the flat filter.
    assert scoped_search_options(options, "col_c") == {"categories": ["Wspolna"]}


# --- several collections ---------------------------------------------------


def test_all_collections_are_checked_and_the_larger_value_wins():
    profiles = [
        (
            "col_a",
            {
                "max_results": 10,
                "hybrid_search": False,
                "rrf_k": 30,
                "rerank_max_results": 100,
            },
        ),
        ("col_b", {"max_results": 50, "rerank_results": True, "rrf_k": 20}),
    ]
    shared, per_collection = merge(profiles)
    assert shared["max_results"] == 50
    assert shared["rrf_k"] == 30
    assert shared["rerank_max_results"] == 100
    # col_b keeps the global hybrid_search=True, col_a switches it off:
    # the larger value (True) wins.
    assert shared["hybrid_search"] is True
    assert shared["rerank_results"] is True
    # Every collection is searched with the same merged tuning ...
    for name in ("col_a", "col_b"):
        assert per_collection[name]["max_results"] == 50
        assert per_collection[name]["rerank_results"] is True
        assert per_collection[name]["hybrid_search"] is True
    # ... completed with the global defaults no collection declared.
    assert shared["max_chunks_per_document"] == 2
    assert shared["dense_weight"] == 0.6


def test_a_collection_without_a_profile_takes_part_with_the_defaults():
    # col_b has no profile, so on its own it is searched with the global
    # max_results=40 -- which is larger than the 10 of col_a.
    shared, _ = merge([("col_a", {"max_results": 10}), ("col_b", {})])
    assert shared["max_results"] == GLOBAL_DEFAULT_SEARCH_OPTIONS["max_results"]
    shared, _ = merge([("col_a", {"max_results": 10}), ("col_b", {"max_results": 5})])
    assert shared["max_results"] == 10


def test_the_request_options_go_on_top_of_the_merged_collections():
    profiles = [
        ("col_a", {"max_results": 10}),
        ("col_b", {"max_results": 50, "rerank_results": True}),
    ]
    shared, per_collection = merge(
        profiles, request={"max_results": 5, "rerank_results": False}
    )
    assert shared["max_results"] == 5
    assert shared["rerank_results"] is False
    assert per_collection["col_a"]["max_results"] == 5
    assert per_collection["col_b"]["rerank_results"] is False


def test_chat_options_sit_between_the_collections_and_the_request():
    profiles = [("col_a", {"max_results": 10}), ("col_b", {"max_results": 20})]
    shared, _ = merge(
        profiles,
        chat={"max_results": 30, "rrf_k": 90},
        request={"max_results": 7},
    )
    assert shared["max_results"] == 7
    assert shared["rrf_k"] == 90


def test_min_similarity_survives_only_if_every_collection_has_one():
    shared, per_collection = merge(
        [("col_a", {"min_similarity": 0.6}), ("col_b", {})]
    )
    assert shared["min_similarity"] is None
    assert per_collection["col_a"]["min_similarity"] is None
    shared, _ = merge(
        [("col_a", {"min_similarity": 0.6}), ("col_b", {"min_similarity": 0.4})]
    )
    assert shared["min_similarity"] == 0.4


def test_lexical_only_needs_every_collection():
    shared, _ = merge([("col_a", {"lexical_only": True}), ("col_b", {})])
    assert shared["lexical_only"] is False
    shared, _ = merge(
        [("col_a", {"lexical_only": True}), ("col_b", {"lexical_only": True})]
    )
    assert shared["lexical_only"] is True


def test_different_categories_per_collection_do_not_change_the_tuning():
    profiles = [("col_a", {"max_results": 10}), ("col_b", {"max_results": 30})]
    request = {
        "collection_search_options": {
            "col_a": {"categories": ["Sport"]},
            "col_b": {"categories": ["Rozrywka"]},
        }
    }
    shared_without, _ = merge(profiles)
    shared, per_collection = merge(profiles, request=request)
    assert shared == shared_without
    assert "categories" not in shared
    assert per_collection["col_a"]["categories"] == ["Sport"]
    assert per_collection["col_b"]["categories"] == ["Rozrywka"]
    assert per_collection["col_a"]["max_results"] == 30
    assert per_collection["col_b"]["max_results"] == 30


def test_collection_profile_categories_are_the_default_scope():
    profiles = [("col_a", {"categories": ["Profilowa"]}), ("col_b", {})]
    _, per_collection = merge(profiles)
    assert per_collection["col_a"]["categories"] == ["Profilowa"]
    assert "categories" not in per_collection["col_b"]
    _, per_collection = merge(
        profiles,
        request={"collection_search_options": {"col_a": {"categories": ["Zadanie"]}}},
    )
    assert per_collection["col_a"]["categories"] == ["Zadanie"]
    assert "categories" not in per_collection["col_b"]


# --- one collection: collection + options ----------------------------------


def test_single_collection_profile_plus_request_and_its_own_categories():
    collection = CollectionOfDocuments(
        name="col_a",
        metadata_json={
            "default_search_options": {"max_results": 10, "rerank_results": True}
        },
    )
    effective = collection.apply_search_defaults(
        {
            "max_results": 25,
            "categories": ["Wspolna"],
            "collection_search_options": {
                "col_a": {"categories": ["Sport"]},
                "col_b": {"categories": ["Rozrywka"]},
            },
        }
    )
    assert effective["max_results"] == 25  # the request wins
    assert effective["rerank_results"] is True  # the profile fills the rest
    assert effective["hybrid_search"] is True  # then the global defaults
    assert effective["categories"] == ["Sport"]  # its own entry, not col_b's
    assert "collection_search_options" not in effective


# --- chat -------------------------------------------------------------------


def test_chat_message_inherits_chat_settings_and_wins_per_key():
    merged = merge_chat_search_options(
        {
            "max_results": 40,
            "hybrid_search": True,
            "categories": ["Sport"],
            "collection_search_options": {"col_a": {"categories": ["Sport"]}},
        },
        {
            "max_results": 10,
            "collection_search_options": {"col_b": {"categories": ["Rozrywka"]}},
        },
    )
    assert merged["max_results"] == 10
    assert merged["hybrid_search"] is True
    assert merged["categories"] == ["Sport"]
    assert merged["collection_search_options"] == {
        "col_a": {"categories": ["Sport"]},
        "col_b": {"categories": ["Rozrywka"]},
    }


# --- validation -------------------------------------------------------------


def test_search_options_validator_accepts_per_collection_categories():
    validated = search_options(
        {
            "max_results": "20",
            "collection_search_options": {
                "col_a": {"categories": ["Sport"], "templates": "3"},
                "col_b": {"categories": ["Rozrywka"]},
            },
        }
    )
    assert validated["max_results"] == 20
    assert validated["collection_search_options"]["col_a"]["templates"] == 3
    assert validated["collection_search_options"]["col_b"]["categories"] == [
        "Rozrywka"
    ]


def test_search_options_validator_rejects_tuning_per_collection():
    with pytest.raises(ValueError, match="max_results"):
        search_options(
            {"collection_search_options": {"col_a": {"max_results": 5}}}
        )


def test_search_options_validator_rejects_bad_per_collection_entries():
    with pytest.raises(ValueError):
        search_options({"collection_search_options": {"col_a": "nope"}})
    with pytest.raises(ValueError):
        search_options(
            {"collection_search_options": {"col_a": {"collection_search_options": {}}}}
        )
    with pytest.raises(ValueError):
        search_options({"collection_search_options": ["col_a"]})
