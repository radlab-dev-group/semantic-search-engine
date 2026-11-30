"""Per-file upload metadata, independent of chunking and of the task transport.

Metadata may be supplied inline as the multipart ``file_metadata`` JSON
string or as an uploaded JSON file in the ``file_metadata_file`` field.
Both forms carry the same object — ``{filename: {"category": str,
"options": {...}}}`` — and are validated against the uploaded ``files[]``
names by :func:`resolve_file_metadata` (full coverage of every non-ZIP
file, exact names first, then unique basenames). The two forms are
mutually exclusive.
"""

import json
from pathlib import Path

#: Multipart field carrying the metadata as an uploaded JSON file.
FILE_METADATA_FILE_FIELD = "file_metadata_file"
#: Multipart field carrying the metadata inline as a JSON string.
FILE_METADATA_FIELD = "file_metadata"
#: Default size limit of the metadata file (10 MiB); overridable with the
#: ``FILE_METADATA_MAX_BYTES`` Django setting.
DEFAULT_FILE_METADATA_MAX_BYTES = 10 * 1024 * 1024


class FileMetadataError(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate file_metadata key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("file_metadata must contain finite JSON values")


def _basename(name):
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def resolve_file_metadata(value, filenames):
    """Validate a complete mapping of ordinary uploads and normalize its keys.

    None means the field was omitted. A supplied mapping must cover every
    non-ZIP file exactly once; archives and their members cannot be targeted.
    Exact names take precedence over an unambiguous basename match.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(
            value, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    if not isinstance(value, dict):
        raise ValueError("file_metadata must be an object")
    json.dumps(value, allow_nan=False)
    filenames = list(filenames)
    if len(set(filenames)) != len(filenames):
        raise ValueError("Ambiguous upload names")
    resolved = {}
    for name, metadata in value.items():
        if not isinstance(name, str) or not name or not _basename(name):
            raise ValueError("Invalid file_metadata name")
        matches = [filename for filename in filenames if filename == name]
        if not matches:
            matches = [
                filename
                for filename in filenames
                if _basename(filename) == _basename(name)
            ]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous file_metadata target")
        target = matches[0]
        if target.lower().endswith(".zip") or target in resolved:
            raise ValueError("Duplicate or ZIP file_metadata target")
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {"category", "options"}
            or not isinstance(metadata["category"], str)
            or not isinstance(metadata["options"], dict)
        ):
            raise ValueError("file_metadata entries require category and options")
        resolved[target] = metadata
    ordinary_files = {
        name for name in filenames if not name.lower().endswith(".zip")
    }
    if set(resolved) != ordinary_files:
        raise ValueError("Missing file_metadata for an uploaded file")
    return resolved


def read_metadata_file_text(
    uploaded_file, *, max_bytes=DEFAULT_FILE_METADATA_MAX_BYTES
):
    """Read a parsed multipart file as bounded UTF-8 text (with optional BOM)."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Invalid file_metadata_file size limit")
    if not uploaded_file.name.lower().endswith(".json"):
        raise ValueError("file_metadata_file must be a .json file")
    size = getattr(uploaded_file, "size", None)
    if size is not None and size > max_bytes:
        raise ValueError("file_metadata_file too large")
    raw = uploaded_file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("file_metadata_file too large")
    return raw.decode("utf-8-sig")


def resolve_file_metadata_file(
    uploaded_file, filenames, *, max_bytes=DEFAULT_FILE_METADATA_MAX_BYTES
):
    """Validate an uploaded JSON file with exactly the same rules as inline JSON."""
    text = read_metadata_file_text(uploaded_file, max_bytes=max_bytes)
    return resolve_file_metadata(text, filenames)


def extract_file_metadata(
    form_data, request_files, filenames, *, max_bytes=DEFAULT_FILE_METADATA_MAX_BYTES
):
    """Resolve either metadata field, or return None for a plain upload."""
    # Reject form parts of the wrong kind instead of dropping them as absent.
    if FILE_METADATA_FILE_FIELD in form_data or request_files.getlist(
        FILE_METADATA_FIELD
    ):
        raise ValueError("Invalid multipart file metadata fields")

    uploads = request_files.getlist(FILE_METADATA_FILE_FIELD)
    if len(uploads) > 1:
        raise ValueError("Only one file_metadata_file is allowed")
    if uploads:
        if FILE_METADATA_FIELD in form_data:
            raise ValueError(
                "file_metadata and file_metadata_file are mutually exclusive"
            )
        return resolve_file_metadata_file(uploads[0], filenames, max_bytes=max_bytes)
    return resolve_file_metadata(form_data.get(FILE_METADATA_FIELD), filenames)


def apply_file_metadata(documents, file_metadata, upload_dir):
    """Merge metadata before hashing/saving, without touching ZIP members.

    Returns (document dictionary, explicit category) pairs. All matches are
    checked before any document is saved, including files ignored by a reader.
    """
    if file_metadata is None:
        return [(document, False) for document in documents]
    root = Path(upload_dir).resolve()
    remaining = set(file_metadata)
    prepared = []
    for document in documents:
        try:
            name = Path(document["filepath"]).resolve().relative_to(root).as_posix()
        except ValueError as exc:
            raise FileMetadataError(
                "Reader result outside upload directory"
            ) from exc
        metadata = file_metadata.get(name)
        if metadata is not None:
            if name not in remaining:
                raise FileMetadataError("Ambiguous file_metadata reader result")
            remaining.remove(name)
            document = dict(document)
            document["category"] = metadata["category"]
            document["options"] = {
                **(document.get("options") or {}),
                **metadata["options"],
            }
        prepared.append((document, metadata is not None))
    if remaining:
        raise FileMetadataError("Uploaded files with metadata were not read")
    return prepared
