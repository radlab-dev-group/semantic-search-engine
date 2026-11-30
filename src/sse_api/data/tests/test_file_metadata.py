import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sse_api.data.core.file_metadata import (
    FILE_METADATA_FILE_FIELD,
    apply_file_metadata,
    extract_file_metadata,
    read_metadata_file_text,
    resolve_file_metadata,
    resolve_file_metadata_file,
)


class FileMetadataTests(unittest.TestCase):
    def setUp(self):
        self.name = "doc:20261022:abc.txt"
        self.entry = {
            "category": "doc",
            "options": {
                "source_file": "docs/guide.md",
                "scope": "project",
                "doc_type": "markdown",
                "nested": {"tags": ["żółć"], "enabled": True, "empty": None},
            },
        }

    def test_worker_metadata_json_round_trip(self):
        metadata = {self.name: self.entry}
        self.assertEqual(
            resolve_file_metadata(json.dumps(metadata), [self.name]), metadata
        )

    def test_exact_and_basename_mapping(self):
        for key in (self.name, "docs/" + self.name, "docs\\" + self.name):
            with self.subTest(key=key):
                self.assertEqual(
                    resolve_file_metadata({key: self.entry}, [self.name]),
                    {self.name: self.entry},
                )

    def test_omission_preserves_legacy_uploads(self):
        self.assertIsNone(resolve_file_metadata(None, ["old.zip", "old.txt"]))
        document = {"category": "legacy", "options": {"reader": True}}
        self.assertEqual(
            apply_file_metadata([document], None, "/unused"), [(document, False)]
        )

    def test_metadata_and_zip_can_share_a_batch(self):
        self.assertEqual(
            resolve_file_metadata({self.name: self.entry}, ["old.ZIP", self.name]),
            {self.name: self.entry},
        )
        self.assertEqual(resolve_file_metadata({}, ["old.zip"]), {})

    def test_invalid_mapping_and_entries(self):
        for value in (
            "{",
            "null",
            "[]",
            [],
            1,
            "{}",
            {self.name: None},
            {self.name: []},
            {self.name: {"category": "doc"}},
            {self.name: {"category": 1, "options": {}}},
            {self.name: {"category": "doc", "options": []}},
            {self.name: {**self.entry, "unknown": True}},
            {self.name: {"category": "doc", "options": {"x": float("nan")}}},
            {"": self.entry},
            {"directory/": self.entry},
            {12: self.entry},
        ):
            with (
                self.subTest(value=value),
                self.assertRaises((TypeError, ValueError)),
            ):
                resolve_file_metadata(value, [self.name])

    def test_non_finite_and_duplicate_json_keys(self):
        for raw in (
            '{"a.txt":{"category":"doc","options":{"x":NaN}}}',
            '{"a.txt":{"category":"doc","options":{"x":Infinity}}}',
            '{"a.txt":{"category":"doc","options":{"x":1e999}}}',
            '{"a.txt":{},"a.txt":{}}',
            '{"a.txt":{"category":"a","category":"b","options":{}}}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                resolve_file_metadata(raw, ["a.txt"])

    def test_missing_extra_duplicate_and_ambiguous_targets(self):
        for metadata, names in (
            ({}, [self.name]),
            ({self.name: self.entry}, [self.name, "other.txt"]),
            ({"missing.txt": self.entry}, [self.name]),
            ({self.name: self.entry}, [self.name, self.name]),
            ({self.name: self.entry, "dir/" + self.name: self.entry}, [self.name]),
            ({"a.txt": self.entry}, ["one/a.txt", "two/a.txt"]),
            ({"archive.zip": self.entry}, ["archive.zip"]),
            ({"nested/a.txt": self.entry}, ["archive.zip"]),
        ):
            with (
                self.subTest(metadata=metadata, names=names),
                self.assertRaises(ValueError),
            ):
                resolve_file_metadata(metadata, names)

    def test_exact_name_wins_over_basename(self):
        metadata = {"one/a.txt": self.entry, "two/a.txt": self.entry}
        self.assertEqual(resolve_file_metadata(metadata, list(metadata)), metadata)

    def test_apply_merges_before_storage_without_mutating_reader_or_zip_members(
        self,
    ):
        with tempfile.TemporaryDirectory() as root:
            document = {
                "filepath": str(Path(root) / self.name),
                "category": "reader",
                "options": {"reader": True, "scope": "old"},
                "pages": [{"page_content": "original"}],
            }
            zipped = {**document, "filepath": str(Path(root) / "nested" / self.name)}
            original = copy.deepcopy(document)
            prepared = apply_file_metadata(
                [document, zipped], {self.name: self.entry}, root
            )
            updated, explicit = prepared[0]
            self.assertTrue(explicit)
            self.assertEqual(updated["category"], "doc")
            self.assertEqual(
                updated["options"], {"reader": True, **self.entry["options"]}
            )
            self.assertEqual(updated["pages"], document["pages"])
            self.assertEqual(document, original)
            self.assertEqual(prepared[1], (zipped, False))

    def test_reader_missing_duplicate_and_outside_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            document = {"filepath": str(Path(root) / self.name), "options": {}}
            for documents in (
                [],
                [document, document],
                [{"filepath": "/outside.txt"}],
            ):
                with (
                    self.subTest(documents=documents),
                    self.assertRaises(ValueError),
                ):
                    apply_file_metadata(documents, {self.name: self.entry}, root)

    def test_empty_explicit_category_is_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            document = {
                "filepath": str(Path(root) / self.name),
                "category": "reader",
            }
            result = apply_file_metadata(
                [document], {self.name: {"category": "", "options": {}}}, root
            )
            self.assertEqual(result[0][0]["category"], "")
            self.assertTrue(result[0][1])


def _metadata_upload(content, name="metadata.json"):
    if isinstance(content, str):
        content = content.encode("utf-8")
    stream = io.BytesIO(content)
    stream.name = name
    stream.size = len(content)
    return stream


class FileMetadataFileTests(unittest.TestCase):
    def setUp(self):
        self.name = "doc:20261022:abc.txt"
        self.entry = {"category": "doc", "options": {"scope": "project"}}
        self.metadata = {self.name: self.entry}

    def test_file_round_trip_and_bom(self):
        payload = json.dumps({"directory/" + self.name: self.entry})
        for raw in (payload, "\ufeff" + payload):
            with self.subTest(bom=raw.startswith("\ufeff")):
                self.assertEqual(
                    resolve_file_metadata_file(
                        _metadata_upload(raw), [self.name, "archive.ZIP"]
                    ),
                    self.metadata,
                )
        self.assertEqual(
            resolve_file_metadata_file(_metadata_upload("{}"), ["archive.zip"]), {}
        )

    def test_file_validated_against_uploaded_names(self):
        for raw, names in (
            ("{}", [self.name]),
            (json.dumps({"missing.txt": self.entry}), [self.name]),
            (json.dumps(self.metadata), [self.name, "other.txt"]),
            (json.dumps({"archive.zip": self.entry}), ["archive.zip"]),
        ):
            with self.subTest(raw=raw, names=names), self.assertRaises(ValueError):
                resolve_file_metadata_file(_metadata_upload(raw), names)

    def test_file_rejects_wrong_extension_empty_and_oversize(self):
        for upload in (
            _metadata_upload("{}", name="metadata.txt"),
            _metadata_upload("{}", name="metadata"),
            _metadata_upload("", name="metadata.json"),
            _metadata_upload("   ", name="metadata.json"),
            _metadata_upload(b"\xff\xfe{}", name="metadata.json"),
        ):
            with self.subTest(upload=upload.name), self.assertRaises(ValueError):
                resolve_file_metadata_file(upload, [self.name])
        with self.assertRaises(ValueError):
            resolve_file_metadata_file(
                _metadata_upload(json.dumps(self.metadata)),
                [self.name],
                max_bytes=8,
            )
        # A declared size above the limit is rejected without reading.
        oversized = _metadata_upload("{}")
        oversized.size = 10**9
        with self.assertRaises(ValueError):
            read_metadata_file_text(oversized, max_bytes=8)
        self.assertEqual(oversized.tell(), 0)

        # Also enforce the limit on bytes read, not just on the reported size.
        misreported = _metadata_upload(b" " * 32)
        misreported.size = 0
        with self.assertRaises(ValueError):
            read_metadata_file_text(misreported, max_bytes=8)
        self.assertEqual(misreported.tell(), 9)

    def test_extract_prefers_file_and_rejects_both_forms(self):
        files = SimpleNamespace(
            getlist=lambda field: (
                [_metadata_upload(json.dumps(self.metadata))]
                if field == FILE_METADATA_FILE_FIELD
                else []
            )
        )
        self.assertEqual(
            extract_file_metadata({}, files, [self.name]), self.metadata
        )
        with self.assertRaises(ValueError):
            extract_file_metadata(
                {"file_metadata": json.dumps(self.metadata)}, files, [self.name]
            )
        empty = SimpleNamespace(getlist=lambda field: [])
        self.assertIsNone(extract_file_metadata({}, empty, [self.name]))
        self.assertEqual(
            extract_file_metadata(
                {"file_metadata": json.dumps(self.metadata)}, empty, [self.name]
            ),
            self.metadata,
        )

    def test_extract_rejects_multiple_metadata_files(self):
        files = SimpleNamespace(
            getlist=lambda field: [
                _metadata_upload("{}"),
                _metadata_upload("{}"),
            ]
        )
        with self.assertRaises(ValueError):
            extract_file_metadata({}, files, [self.name])
