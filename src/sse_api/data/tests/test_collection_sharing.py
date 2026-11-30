import json
import tempfile
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework.test import APIRequestFactory, force_authenticate

from sse_api.data.api import (
    AddAndIndexTextsFromEP,
    DeleteCollection,
    DeleteDocumentsFromCollection,
    DeleteTextsFromCollection,
    GetDocumentContent,
    ListCollections,
    ListDocumentsFromCollection,
    ListOrganisationUsers,
    SetCollectionOptions,
    SetCollectionSharing,
    SetDocumentsUseInSearch,
    UploadAndIndexFilesToCollection,
)
from sse_api.data.models import (
    CollectionOfDocuments,
    Document,
    DocumentPage,
    DocumentPageText,
)
from sse_api.engine.controllers.database.relational_db import RelationalDBController
from sse_api.system.models import Organisation, OrganisationUser


def _make_org_user(
    org: Organisation, username: str, first_name: str = ""
) -> OrganisationUser:
    auth_user = User.objects.create_user(
        username=username,
        password="secret",
        email=f"{username}@example.com",
        first_name=first_name,
    )
    return OrganisationUser.objects.create(organisation=org, auth_user=auth_user)


class CollectionSharingTestCase(TestCase):
    INDEXING_OPTS = {
        "prepare_proper_pages": True,
        "merge_document_pages": False,
        "clear_text": True,
        "use_text_denoiser": False,
        "check_text_lang": False,
        "max_tokens_in_chunk": 128,
        "number_of_overlap_tokens": 0,
    }

    def setUp(self):
        self.factory = APIRequestFactory()
        self.org = Organisation.objects.create(name="RadLab")
        self.other_org = Organisation.objects.create(name="External")

        self.owner = _make_org_user(self.org, "owner", "Jan")
        self.colleague_a = _make_org_user(self.org, "colleague_a", "Anna")
        self.colleague_b = _make_org_user(self.org, "colleague_b", "Piotr")
        self.outsider = _make_org_user(self.other_org, "outsider", "Ewa")

        self.collection = CollectionOfDocuments.objects.create(
            name="owner_docs",
            display_name="Dokumenty właściciela",
            description="Kolekcja testowa",
            created_by=self.owner,
            model_embedder="embedder-a",
            model_reranker="reranker-a",
        )
        self.doc = Document.objects.create(
            name="regulamin.pdf",
            collection=self.collection,
            category="prawo",
            added_by=self.owner,
            path="/tmp/regulamin.pdf",
            relative_path="/",
            document_hash="hash-1",
            use_in_search=True,
        )
        page = DocumentPage.objects.create(document=self.doc, page_number=1)
        self.chunk = DocumentPageText.objects.create(
            page=page,
            text_number=1,
            text_chunk_type="clear_texts",
            text_str="Treść regulaminu organizacyjnego.",
            text_hash="chunk-hash-1",
        )

    def _get(self, view, user, params=None):
        req = self.factory.get("/", params or {})
        force_authenticate(req, user=user.auth_user)
        return view.as_view()(req)

    def _post_json(self, view, user, payload):
        req = self.factory.post("/", payload, format="json")
        force_authenticate(req, user=user.auth_user)
        return view.as_view()(req)

    def _post_multipart(self, view, user, payload):
        req = self.factory.post("/", payload, format="multipart")
        force_authenticate(req, user=user.auth_user)
        return view.as_view()(req)

    def _list_collections_for(self, user):
        names = list(CollectionOfDocuments.objects.values_list("name", flat=True))
        with patch("sse_api.data.api.SemanticDBController") as sem_cls:
            sem_cls.return_value.collections.return_value = names
            resp = self._get(ListCollections, user)
        self.assertTrue(resp.data["status"])
        return resp.data["body"]["collections"]

    def test_list_organisation_users_scopes_to_caller_organisation(self):
        inactive_auth = User.objects.create_user(
            username="inactive_user", password="secret", is_active=False
        )
        OrganisationUser.objects.create(
            organisation=self.org, auth_user=inactive_auth
        )

        resp = self._get(ListOrganisationUsers, self.owner)
        self.assertTrue(resp.data["status"])
        body = resp.data["body"]
        self.assertEqual(body["organisation"], "RadLab")
        self.assertEqual(body["current_user"], "owner")
        usernames = [u["username"] for u in body["users"]]
        self.assertEqual(usernames, ["colleague_a", "colleague_b", "owner"])
        by_name = {u["username"]: u for u in body["users"]}
        self.assertTrue(by_name["owner"]["is_self"])
        self.assertFalse(by_name["colleague_a"]["is_self"])
        self.assertEqual(by_name["colleague_a"]["display_name"], "Anna")
        self.assertNotIn("outsider", usernames)
        self.assertNotIn("inactive_user", usernames)

    def test_private_by_default_and_share_with_organisation(self):
        self.assertEqual(
            [c["name"] for c in self._list_collections_for(self.colleague_a)], []
        )

        resp = self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "organisation",
                "permission": "read",
            },
        )
        self.assertTrue(resp.data["status"])
        self.assertEqual(
            resp.data["body"]["sharing"],
            {
                "scope": "organisation",
                "shared_with_organisation": True,
                "shared_users": [],
                "shared_users_count": 0,
                "shared_groups": [],
                "permission": "read",
            },
        )

        # Both colleagues in the same organisation see it; outsider does not.
        for colleague in (self.colleague_a, self.colleague_b):
            items = self._list_collections_for(colleague)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["name"], self.collection.name)
            self.assertEqual(items[0]["owner"], "owner")
            self.assertFalse(items[0]["is_owner"])
            self.assertFalse(items[0]["can_edit"])
            self.assertEqual(items[0]["document_count"], 1)
            self.assertEqual(items[0]["active_document_count"], 1)

        self.assertEqual(self._list_collections_for(self.outsider), [])
        self.assertEqual(
            list(
                RelationalDBController.get_visible_collections(
                    self.colleague_a, check_in_organisation=False
                )
            ),
            [],
        )

    def test_share_with_selected_users_and_privacy_of_recipient_list(self):
        resp = self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "users",
                "permission": "write",
                "usernames[]": ["colleague_a", "owner"],
            },
        )
        self.assertTrue(resp.data["status"])
        self.assertEqual(resp.data["body"]["sharing"]["scope"], "users")
        self.assertEqual(
            resp.data["body"]["sharing"]["shared_users"], ["colleague_a"]
        )
        self.assertEqual(resp.data["body"]["sharing"]["permission"], "write")

        # Owner sees full shared_users list.
        owner_items = self._list_collections_for(self.owner)
        self.assertTrue(owner_items[0]["is_owner"])
        self.assertTrue(owner_items[0]["can_edit"])
        self.assertEqual(owner_items[0]["sharing"]["shared_users"], ["colleague_a"])

        # Selected colleague sees collection and can_edit=True, without leaking recipient logins.
        colleague_a_items = self._list_collections_for(self.colleague_a)
        self.assertEqual(len(colleague_a_items), 1)
        self.assertFalse(colleague_a_items[0]["is_owner"])
        self.assertTrue(colleague_a_items[0]["can_edit"])
        self.assertEqual(colleague_a_items[0]["sharing"]["shared_users"], [])
        self.assertEqual(colleague_a_items[0]["sharing"]["shared_users_count"], 1)

        # Unselected colleague in same org and outsider in another org cannot see it.
        self.assertEqual(self._list_collections_for(self.colleague_b), [])
        self.assertEqual(self._list_collections_for(self.outsider), [])

        # Switching back to private revokes access.
        revoke = self._post_json(
            SetCollectionSharing,
            self.owner,
            {"collection_name": self.collection.name, "scope": "private"},
        )
        self.assertTrue(revoke.data["status"])
        self.assertEqual(self._list_collections_for(self.colleague_a), [])

    def test_sharing_validation_errors_and_non_owner_rejection(self):
        # Empty user list for scope="users" is rejected.
        empty_resp = self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "users",
                "usernames[]": [],
            },
        )
        self.assertFalse(empty_resp.data["status"])
        self.assertEqual(empty_resp.data["errors"][0]["error_code"], "000009_DATA")

        # Cross-organisation username is rejected.
        cross_resp = self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "users",
                "usernames[]": ["outsider"],
            },
        )
        self.assertFalse(cross_resp.data["status"])
        self.assertEqual(cross_resp.data["errors"][0]["error_code"], "000010_DATA")

        # Non-owner cannot change sharing even when granted write permission.
        self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "organisation",
                "permission": "write",
            },
        )
        non_owner_resp = self._post_json(
            SetCollectionSharing,
            self.colleague_a,
            {"collection_name": self.collection.name, "scope": "private"},
        )
        self.assertFalse(non_owner_resp.data["status"])

    def test_read_only_vs_write_permissions_and_owner_only_mutations(self):
        # 1. Read-only share: can read/preview, cannot upload or index texts.
        self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "organisation",
                "permission": "read",
            },
        )
        docs_resp = self._get(
            ListDocumentsFromCollection,
            self.colleague_a,
            {"collection_name": self.collection.name, "with_disabled": "true"},
        )
        self.assertTrue(docs_resp.data["status"])
        self.assertEqual(len(docs_resp.data["body"]["documents"]), 1)

        preview_resp = self._get(
            GetDocumentContent,
            self.colleague_a,
            {
                "collection_name": self.collection.name,
                "document_name": "regulamin.pdf",
            },
        )
        self.assertTrue(preview_resp.data["status"])

        text_denied = self._post_json(
            AddAndIndexTextsFromEP,
            self.colleague_a,
            {
                "collection_name": self.collection.name,
                "indexing_options": self.INDEXING_OPTS,
                "texts[]": [
                    {
                        "filepath": "nowy.txt",
                        "relative_filepath": "/",
                        "category": "info",
                        "pages": [{"page_content": "Nowy dokument w kolekcji."}],
                    }
                ],
            },
        )
        self.assertFalse(text_denied.data["status"])
        self.assertEqual(text_denied.data["errors"][0]["error_code"], "000008_DATA")

        upload_denied = self._post_multipart(
            UploadAndIndexFilesToCollection,
            self.colleague_a,
            {
                "collection_name": self.collection.name,
                "indexing_options": json.dumps(self.INDEXING_OPTS),
                "files[]": SimpleUploadedFile("a.txt", b"Nowa tresc pliku"),
            },
        )
        self.assertFalse(upload_denied.data["status"])
        self.assertEqual(
            upload_denied.data["errors"][0]["error_code"], "000008_DATA"
        )

        # 2. Upgrade to write: contributor can index texts & upload files into
        # the owner's collection without creating a duplicate collection row,
        # while destructive/admin endpoints stay owner-only.
        self._post_json(
            SetCollectionSharing,
            self.owner,
            {
                "collection_name": self.collection.name,
                "scope": "organisation",
                "permission": "write",
            },
        )

        def _passthrough_chunker(texts, _max_tokens, _overlap):
            return [[t] for t in texts]

        with (
            tempfile.TemporaryDirectory() as tmp_upload_dir,
            patch("sse_api.data.api.UPLOAD_DIR", tmp_upload_dir),
            patch("sse_api.data.indexing_queue.async_indexing", return_value=False),
            patch(
                "sse_api.data.indexing_pipeline.reading_processes",
                return_value=1,
            ),
            patch(
                "sse_api.engine.controllers.database.relational_db.token_chunker_for",
                return_value=_passthrough_chunker,
            ),
            patch("sse_api.data.indexing_pipeline.semantic_controller_for"),
        ):
            upload_ok = self._post_multipart(
                UploadAndIndexFilesToCollection,
                self.colleague_a,
                {
                    "collection_name": self.collection.name,
                    "indexing_options": json.dumps(self.INDEXING_OPTS),
                    "files[]": SimpleUploadedFile(
                        "wspolny.txt",
                        "Wspólna treść dokumentu do indeksu w kolekcji.".encode(
                            "utf-8"
                        ),
                    ),
                },
            )
        self.assertTrue(upload_ok.data["status"])
        self.assertEqual(
            CollectionOfDocuments.objects.filter(name=self.collection.name).count(),
            1,
        )
        self.assertTrue(
            Document.objects.filter(
                collection=self.collection, name="wspolny.txt"
            ).exists()
        )

        # Owner-only actions are still refused for write contributor:
        for view, payload in (
            (DeleteCollection, {"collection_name": self.collection.name}),
            (
                DeleteDocumentsFromCollection,
                {
                    "collection_name": self.collection.name,
                    "documents[]": ["regulamin.pdf"],
                },
            ),
            (
                DeleteTextsFromCollection,
                {
                    "collection_name": self.collection.name,
                    "chunk_ids[]": [self.chunk.pk],
                },
            ),
            (
                SetDocumentsUseInSearch,
                {
                    "collection_name": self.collection.name,
                    "documents[]": ["regulamin.pdf"],
                    "use_in_search": False,
                },
            ),
            (
                SetCollectionOptions,
                {
                    "collection_name": self.collection.name,
                    "search_options": {"max_results": 10},
                },
            ),
        ):
            with self.subTest(view=view.__name__):
                denied = self._post_json(view, self.colleague_a, payload)
                self.assertFalse(denied.data["status"])
