"""Wire-format tests of collection-sharing methods on :class:`sse_lib.SSEClient`."""

from __future__ import annotations

import unittest

from sse_lib import Collection, SSEValueError

from support import build_client, ok


class CollectionSharingClientTest(unittest.TestCase):
    def test_list_organisation_users_filters_self_when_requested(self):
        body = {
            "organisation": "RadLab",
            "current_user": "owner",
            "users": [
                {
                    "username": "anna",
                    "display_name": "Anna Nowak",
                    "email": "anna@example.com",
                    "is_self": False,
                },
                {
                    "username": "owner",
                    "display_name": "Owner",
                    "email": "owner@example.com",
                    "is_self": True,
                },
            ],
        }
        client = build_client([ok(body), ok(body)])
        all_members = client.list_organisation_users()
        self.assertEqual([m.username for m in all_members], ["anna", "owner"])
        colleagues = client.list_organisation_users(include_self=False)
        self.assertEqual([m.username for m in colleagues], ["anna"])
        self.assertEqual(colleagues[0].display_name, "Anna Nowak")

        call = client.fake_session.calls[0]
        self.assertEqual(call.method, "GET")
        self.assertEqual(call.url, "http://sse.test:8271/api/organisation_users")

    def test_set_collection_sharing_sends_expected_wire_payload(self):
        sharing_body = {
            "collection_name": "owner_col",
            "sharing": {
                "scope": "users",
                "shared_with_organisation": False,
                "shared_users": ["anna", "piotr"],
                "shared_users_count": 2,
                "shared_groups": [],
                "permission": "write",
            },
        }
        client = build_client([ok(sharing_body)])
        sharing = client.set_collection_sharing(
            "owner_col",
            "users",
            permission="write",
            usernames=["anna", "piotr"],
        )
        self.assertEqual(sharing.scope, "users")
        self.assertEqual(sharing.permission, "write")
        self.assertEqual(sharing.shared_users, ["anna", "piotr"])
        self.assertEqual(sharing.shared_users_count, 2)

        call = client.fake_session.calls[0]
        self.assertEqual(call.method, "POST")
        self.assertEqual(call.url, "http://sse.test:8271/api/set_collection_sharing")
        self.assertEqual(
            call.json,
            {
                "collection_name": "owner_col",
                "scope": "users",
                "permission": "write",
                "usernames[]": ["anna", "piotr"],
                "lang": "pl",
            },
        )

    def test_set_collection_sharing_validates_inputs(self):
        client = build_client([])
        with self.assertRaises(SSEValueError):
            client.set_collection_sharing("col", "everyone")
        with self.assertRaises(SSEValueError):
            client.set_collection_sharing("col", "organisation", permission="admin")
        with self.assertRaises(SSEValueError):
            client.set_collection_sharing("col", "users", usernames="anna")

    def test_collection_from_api_parses_sharing_and_ownership(self):
        col = Collection.from_api(
            {
                "id": 5,
                "name": "shared_col",
                "display_name": "Wspólna kolekcja",
                "owner": "jan",
                "is_owner": False,
                "can_edit": True,
                "sharing": {
                    "scope": "organisation",
                    "shared_with_organisation": True,
                    "shared_users": [],
                    "shared_users_count": 0,
                    "permission": "write",
                },
            }
        )
        self.assertEqual(col.owner, "jan")
        self.assertFalse(col.is_owner)
        self.assertTrue(col.can_edit)
        self.assertEqual(col.sharing.scope, "organisation")
        self.assertTrue(col.sharing.shared_with_organisation)
        self.assertEqual(col.sharing.permission, "write")
