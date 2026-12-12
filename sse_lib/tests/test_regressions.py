from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from sse_lib import (
    GenerativeOptions,
    IndexingOptions,
    SearchOptions,
    SSEAuthenticationError,
    SSEClient,
    SSEValueError,
    build_options,
)
from support import HOST, FakeSession, INDEXING, build_client, ok, response


class OptionsRegressionTest(unittest.TestCase):
    def test_unknown_dictionary_options_are_preserved(self):
        for cls in (SearchOptions, GenerativeOptions):
            with self.subTest(cls=cls):
                self.assertEqual(
                    build_options(cls, {"custom_option": 1}).to_dict(),
                    {"custom_option": 1},
                )

    def test_unknown_indexing_dictionary_option_is_rejected(self):
        with self.assertRaises(SSEValueError):
            build_options(IndexingOptions, {"custom_option": 1})

    def test_keywords_override_extra_and_dictionary_values(self):
        options = build_options(
            SearchOptions,
            {"extra": {"custom_option": 1}, "custom_option": 2},
            {"custom_option": 3},
        )
        self.assertEqual(options.to_dict(), {"custom_option": 3})


class ClientRegressionTest(unittest.TestCase):
    def test_indexing_dictionary_does_not_reset_client_defaults(self):
        client = build_client(
            [ok({})], default_indexing_options={"clear_text": False}
        )
        client.index_documents(
            "docs",
            ["text"],
            indexing_options={
                "max_tokens_in_chunk": 200,
                "number_of_overlap_tokens": 0,
            },
        )
        payload = client.fake_session.calls[0].json
        self.assertFalse(payload["indexing_options"]["clear_text"])
        self.assertEqual(payload["indexing_options"]["max_tokens_in_chunk"], 200)

    def test_get_forwards_request_options(self):
        client = build_client([ok({"collections": []})])
        result = client.get("collections", unwrap=False, headers={"X-Test": "yes"})
        self.assertEqual(result, {"status": True, "body": {"collections": []}})
        self.assertEqual(client.fake_session.calls[0].headers["X-Test"], "yes")

    def test_tuple_documents_are_a_sequence(self):
        client = build_client([ok({})])
        client.index_documents("docs", ("text A", "text B"), **INDEXING)
        documents = client.fake_session.calls[0].json["texts[]"]
        self.assertEqual(
            [doc["pages"][0]["page_content"] for doc in documents],
            ["text A", "text B"],
        )

    def test_single_file_tuple_is_still_supported(self):
        client = build_client([ok({})])
        client.upload_files("docs", ("a.txt", b"text"), **INDEXING)
        self.assertEqual(len(client.fake_session.calls[0].files), 1)
        self.assertEqual(
            client.fake_session.calls[0].files[0][1][:2], ("a.txt", b"text")
        )

    def test_explicit_empty_prefix_overrides_environment(self):
        with patch.dict("os.environ", {"SSE_API_PREFIX": "custom"}):
            client = SSEClient(HOST, api_prefix="", session=FakeSession())
        self.assertEqual(client.base_url, HOST)

    def test_chat_message_without_a_scope_leaves_the_scope_to_the_chat(self):
        # A message does not have to repeat the collection: the server keeps
        # the scope the chat was created with, so the client must not send a
        # ``collection_name`` at all (a blank one would not fall back).
        client = build_client([ok({"generated_assistant_message": "a"})])
        client.send_chat_message(1, "question")
        payload = client.fake_session.calls[0].json
        self.assertNotIn("collection_name", payload)
        self.assertNotIn("collection_names", payload)

    def test_chat_message_with_an_empty_selection_is_rejected(self):
        client = build_client([])
        with self.assertRaisesRegex(SSEValueError, "collection"):
            client.send_chat_message(1, "question", collection=[])
        self.assertEqual(client.fake_session.calls, [])

    def test_search_preserves_custom_options_through_client_defaults(self):
        client = build_client([ok({})], default_search_options={"custom": 1})
        client.search("docs", "q", {"custom": 2})
        sent = json.loads(client.fake_session.calls[0].json["options"])
        self.assertEqual(sent["custom"], 2)

    def test_password_client_recovers_once_from_an_unauthorised_response(self):
        client = build_client(
            [
                response({"detail": "expired"}, status_code=401),
                response({"token": "fresh-token"}),
                ok({"collections": []}),
            ],
            token="expired-token",
            username="alice",
            password="secret",
        )
        self.assertEqual(client.list_collections(), [])
        calls = client.fake_session.calls
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[1].url.endswith("/login"))
        self.assertEqual(calls[2].headers["Authorization"], "Token fresh-token")

    def test_oauth_client_refreshes_an_expired_access_token(self):
        client = build_client(
            [
                response({"token": "old", "refresh_token": "refresh-1"}),
                response({"detail": "expired"}, status_code=401),
                response({"token": "new", "refresh_token": "refresh-2"}),
                ok({"collections": []}),
            ],
            token=None,
        )
        client.login_with_code("code", "state")
        self.assertEqual(client.list_collections(), [])
        calls = client.fake_session.calls
        self.assertTrue(calls[2].url.endswith("/refresh_token"))
        self.assertEqual(calls[2].json, {"refresh_token": "refresh-1"})
        self.assertEqual(calls[3].headers["Authorization"], "Token new")
        self.assertEqual(client.refresh_token, "refresh-2")

    def test_static_token_is_not_retried_without_a_recovery_credential(self):
        client = build_client(
            [response({"detail": "revoked"}, status_code=401)],
            token="static-token",
        )
        with self.assertRaises(SSEAuthenticationError):
            client.list_collections()
        self.assertEqual(len(client.fake_session.calls), 1)

    def test_failed_recovery_does_not_start_a_login_loop(self):
        client = build_client(
            [
                response({"detail": "expired"}, status_code=401),
                response({"token": "still-rejected"}),
                response({"detail": "forbidden"}, status_code=403),
            ],
            token="expired",
            username="alice",
            password="secret",
        )
        with self.assertRaises(SSEAuthenticationError):
            client.list_collections()
        self.assertEqual(len(client.fake_session.calls), 3)
