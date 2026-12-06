"""
The technical name of a collection.

``CollectionOfDocuments.name`` names the collection in Milvus as well, so a
name which is not an identifier (``"Moje dokumenty z 2024 (v2)!"``) would be
stored in PostgreSQL while the vector database refuses it.  The tests cover
the cleaning itself and the one endpoint which creates a collection, with the
relational database real and Milvus mocked.
"""

from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIRequestFactory, force_authenticate

from sse_api.data.api import NewCollection
from sse_api.data.core.naming import (
    MILVUS_COLLECTION_NAME_MAX_LENGTH,
    clean_collection_name,
    is_clean_collection_name,
)
from sse_api.data.models import CollectionOfDocuments
from sse_api.system.models import Organisation, OrganisationUser


class CleanCollectionNameTests(SimpleTestCase):
    def test_spaces_and_punctuation_become_one_underscore(self):
        self.assertEqual(clean_collection_name("Moje dokumenty"), "moje_dokumenty")
        self.assertEqual(
            clean_collection_name("  Raport   kwartaalny -- v2 (końcowy)!  "),
            "raport_kwartaalny_v2_koncowy",
        )

    def test_accents_and_polish_letters_are_folded(self):
        self.assertEqual(clean_collection_name("ąęó Łśżźć Ź"), "aeo_lszzc_z")
        self.assertEqual(clean_collection_name("Straße"), "strasse")
        self.assertEqual(clean_collection_name("Ünïcodé"), "unicode")

    def test_repeated_and_edge_separators_are_dropped(self):
        self.assertEqual(clean_collection_name("a__b"), "a_b")
        self.assertEqual(clean_collection_name("__docs__"), "docs")
        self.assertEqual(clean_collection_name("docs..."), "docs")

    def test_a_name_starting_with_a_digit_gets_a_leading_underscore(self):
        self.assertEqual(clean_collection_name("2024 raport"), "_2024_raport")
        self.assertEqual(clean_collection_name("2fa"), "_2fa")

    def test_nothing_usable_leaves_an_empty_name(self):
        for value in ("", "   ", "___", "...", None):
            with self.subTest(value=value):
                self.assertEqual(clean_collection_name(value), "")

    def test_the_length_is_capped(self):
        long_name = clean_collection_name("x" * 400)
        self.assertEqual(len(long_name), MILVUS_COLLECTION_NAME_MAX_LENGTH)
        self.assertFalse(long_name.endswith("_"))

    def test_the_cap_survives_the_leading_underscore(self):
        digits = clean_collection_name("7" * 400)
        self.assertTrue(digits.startswith("_"))
        self.assertEqual(len(digits), MILVUS_COLLECTION_NAME_MAX_LENGTH)

    def test_a_shorter_cap_keeps_the_beginning_of_the_name(self):
        cleaned = clean_collection_name("user_docs_long", max_length=10)
        # cut at the separator, which is then dropped rather than kept at the end
        self.assertEqual(cleaned, "user_docs")
        self.assertEqual(
            clean_collection_name(
                "user_docs", max_length=MILVUS_COLLECTION_NAME_MAX_LENGTH
            ),
            "user_docs",
        )

    def test_is_clean_tells_an_identifier_from_a_typed_name(self):
        self.assertTrue(is_clean_collection_name("user_docs"))
        self.assertTrue(is_clean_collection_name("  user_docs "))
        self.assertFalse(is_clean_collection_name("user docs"))
        self.assertFalse(is_clean_collection_name("user-docs"))
        self.assertFalse(is_clean_collection_name("user_docs!"))
        self.assertFalse(is_clean_collection_name(""))
        self.assertFalse(is_clean_collection_name(None))


class NewCollectionNameTests(TestCase):
    """``POST new_collection``: the name both databases are told about."""

    def setUp(self):
        self.factory = APIRequestFactory()
        organisation = Organisation.objects.create(name="naming org")
        auth_user = User.objects.create_user(username="naming-user")
        self.organisation_user = OrganisationUser.objects.create(
            auth_user=auth_user, organisation=organisation
        )

    def create(self, collection_name):
        with (
            patch("sse_api.data.api.SemanticDBController") as semantic_db,
            patch(
                "sse_api.engine.controllers.database.relational_db."
                "EmbeddingModelsConfig.get_embedder_vector_size",
                return_value=8,
            ),
        ):
            request = self.factory.post(
                "/",
                {
                    "collection_name": collection_name,
                    "collection_display_name": collection_name,
                    "collection_description": "Naming tests",
                    "model_embedder": "test-embedder",
                    "model_reranker": "test-reranker",
                    "embedder_index_type": "HNSW",
                },
                format="json",
            )
            force_authenticate(request, user=self.organisation_user.auth_user)
            response = NewCollection.as_view()(request)
        return response, semantic_db

    def stored_names(self):
        return list(CollectionOfDocuments.objects.values_list("name", flat=True))

    def test_a_typed_name_is_cleaned_before_both_databases_see_it(self):
        response, semantic_db = self.create("Moje dokumenty (v2)!")
        self.assertTrue(response.data["status"])
        self.assertEqual(self.stored_names(), ["moje_dokumenty_v2"])
        self.assertEqual(
            response.data["body"]["collection_name"], "moje_dokumenty_v2"
        )
        kwargs = semantic_db.return_value.get_add_collection.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], "moje_dokumenty_v2")

    def test_the_same_clean_name_is_answered_for_a_clean_one(self):
        response, _semantic_db = self.create("user_docs")
        self.assertTrue(response.data["status"])
        self.assertEqual(self.stored_names(), ["user_docs"])
        self.assertEqual(response.data["body"]["collection_name"], "user_docs")

    def test_a_name_which_cleans_to_nothing_is_refused(self):
        # a blank name never reaches the view (required_text), "!!!" does
        response, _semantic_db = self.create("!!!")
        self.assertFalse(response.data["status"])
        self.assertEqual(response.data["errors"][0]["error_code"], "e__data_502")
        self.assertEqual(self.stored_names(), [])
        semantic_db = _semantic_db
        self.assertEqual(semantic_db.return_value.get_add_collection.call_count, 0)
