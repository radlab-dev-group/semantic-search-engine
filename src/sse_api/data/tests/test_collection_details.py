"""
The details of a collection a person reads (``POST update_collection``).

The technical name of a collection is its name in Milvus and stays as it is
after it is created; the display name and the description are the half a
person edits, and only the owner of the collection may edit them.  Tests use
a real (in memory) relational database.
"""

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse
from rest_framework.test import APIRequestFactory, force_authenticate
from unittest.mock import patch

from sse_api.data.api import ListCollections, UpdateCollection
from sse_api.data.core.constants import (
    MAX_COLLECTION_DESCRIPTION_LENGTH,
    MAX_COLLECTION_DISPLAY_NAME_LENGTH,
)
from sse_api.data.models import CollectionOfDocuments
from sse_api.system.models import Organisation, OrganisationUser

INVALID_PARAMS_CODE = "e__data_502"
COLLECTION_NOT_FOUND_CODE = "000002___chat"


def _make_org_user(organisation: Organisation, username: str) -> OrganisationUser:
    auth_user = User.objects.create_user(username=username, password="secret")
    return OrganisationUser.objects.create(
        organisation=organisation, auth_user=auth_user
    )


class UpdateCollectionTests(TestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        organisation = Organisation.objects.create(name="details org")
        self.owner = _make_org_user(organisation, "owner")
        self.sharee = _make_org_user(organisation, "sharee")
        self.collection = CollectionOfDocuments.objects.create(
            name="owner_docs",
            display_name="Dokumenty właściciela",
            description="Kolekcja testowa",
            created_by=self.owner,
            model_embedder="embedder-a",
            model_reranker="reranker-a",
        )
        self.collection.visible_to_users.add(self.sharee)
        self.collection.shared_permission = "write"

    def update(self, user, payload, fmt="json"):
        request = self.factory.post("/", payload, format=fmt)
        force_authenticate(request, user=user.auth_user)
        return UpdateCollection.as_view()(request)

    def reload(self):
        return CollectionOfDocuments.objects.get(pk=self.collection.pk)

    # --- the edit itself ---------------------------------------------------

    def test_the_owner_edits_both_texts(self):
        response = self.update(
            self.owner,
            {
                "collection_name": "owner_docs",
                "collection_display_name": "Dokumenty działu",
                "collection_description": "  Regulaminy i umowy  ",
            },
        )
        self.assertTrue(response.data["status"])
        self.assertEqual(
            response.data["body"],
            {
                "collection_name": "owner_docs",
                "display_name": "Dokumenty działu",
                "description": "Regulaminy i umowy",
            },
        )
        collection = self.reload()
        self.assertEqual(collection.display_name, "Dokumenty działu")
        self.assertEqual(collection.description, "Regulaminy i umowy")
        # the technical name is not touched
        self.assertEqual(collection.name, "owner_docs")

    def test_one_text_at_a_time_is_enough(self):
        response = self.update(
            self.owner,
            {
                "collection_name": "owner_docs",
                "collection_description": "Tylko opis",
            },
        )
        self.assertTrue(response.data["status"])
        collection = self.reload()
        self.assertEqual(collection.display_name, "Dokumenty właściciela")
        self.assertEqual(collection.description, "Tylko opis")

        response = self.update(
            self.owner,
            {
                "collection_name": "owner_docs",
                "collection_display_name": "Tylko nazwa",
            },
        )
        self.assertTrue(response.data["status"])
        collection = self.reload()
        self.assertEqual(collection.display_name, "Tylko nazwa")
        self.assertEqual(collection.description, "Tylko opis")

    def test_an_empty_description_clears_it(self):
        response = self.update(
            self.owner,
            {"collection_name": "owner_docs", "collection_description": ""},
        )
        self.assertTrue(response.data["status"])
        self.assertEqual(response.data["body"]["description"], "")
        self.assertEqual(self.reload().description, "")

    def test_a_form_encoded_edit_is_the_same(self):
        response = self.update(
            self.owner,
            {
                "collection_name": "owner_docs",
                "collection_display_name": "Formularz",
                "collection_description": "Wysłany formularzem",
            },
            fmt="multipart",
        )
        self.assertTrue(response.data["status"])
        self.assertEqual(self.reload().display_name, "Formularz")

    def test_the_ceilings_of_the_two_texts(self):
        response = self.update(
            self.owner,
            {
                "collection_name": "owner_docs",
                "collection_display_name": "n" * MAX_COLLECTION_DISPLAY_NAME_LENGTH,
                "collection_description": "o" * MAX_COLLECTION_DESCRIPTION_LENGTH,
            },
        )
        self.assertTrue(response.data["status"])
        name = "n" * MAX_COLLECTION_DISPLAY_NAME_LENGTH
        description = "o" * MAX_COLLECTION_DESCRIPTION_LENGTH

        self.assertFalse(
            self.update(
                self.owner,
                {
                    "collection_name": "owner_docs",
                    "collection_display_name": "n"
                    * (MAX_COLLECTION_DISPLAY_NAME_LENGTH + 1),
                },
            ).data["status"]
        )
        self.assertFalse(
            self.update(
                self.owner,
                {
                    "collection_name": "owner_docs",
                    "collection_description": "o"
                    * (MAX_COLLECTION_DESCRIPTION_LENGTH + 1),
                },
            ).data["status"]
        )
        # the two which do not fit changed nothing
        collection = self.reload()
        self.assertEqual(collection.display_name, name)
        self.assertEqual(collection.description, description)

    # --- refusals ----------------------------------------------------------

    def test_a_refusal_says_so(self):
        cases = {
            # nothing to change
            "nothing": ({"collection_name": "owner_docs"}, INVALID_PARAMS_CODE),
            # an empty display name would show the card under its own name
            "blank name": (
                {
                    "collection_name": "owner_docs",
                    "collection_display_name": "   ",
                },
                INVALID_PARAMS_CODE,
            ),
            "a list instead of a text": (
                {
                    "collection_name": "owner_docs",
                    "collection_display_name": ["Dokumenty"],
                },
                INVALID_PARAMS_CODE,
            ),
            "a collection of nobody": (
                {
                    "collection_name": "missing",
                    "collection_display_name": "Dokumenty",
                },
                COLLECTION_NOT_FOUND_CODE,
            ),
        }
        for label, (payload, code) in cases.items():
            with self.subTest(case=label):
                response = self.update(self.owner, payload)
                self.assertFalse(response.data["status"])
                self.assertEqual(response.data["errors"][0]["error_code"], code)
        self.assertEqual(self.reload().display_name, "Dokumenty właściciela")

    def test_a_shared_collection_belongs_to_its_owner(self):
        # the sharee has write access (it may add documents) but the collection
        # is edited by its owner only, as with the options and the sharing
        response = self.update(
            self.sharee,
            {
                "collection_name": "owner_docs",
                "collection_display_name": "Podrobione",
            },
        )
        self.assertFalse(response.data["status"])
        self.assertEqual(
            response.data["errors"][0]["error_code"], COLLECTION_NOT_FOUND_CODE
        )
        self.assertEqual(self.reload().display_name, "Dokumenty właściciela")

    def test_the_endpoint_is_registered(self):
        self.assertEqual(reverse("update_collection"), "/api/update_collection")

    def test_the_edited_collection_is_read_back_by_collections(self):
        self.update(
            self.owner,
            {"collection_name": "owner_docs", "collection_display_name": "Nowe"},
        )
        request = self.factory.get("/", {})
        force_authenticate(request, user=self.owner.auth_user)
        with patch("sse_api.data.api.SemanticDBController") as semantic_db:
            semantic_db.return_value.collections.return_value = ["owner_docs"]
            response = ListCollections.as_view()(request)
        listed = {
            entry["name"]: entry for entry in response.data["body"]["collections"]
        }
        self.assertEqual(listed["owner_docs"]["display_name"], "Nowe")
