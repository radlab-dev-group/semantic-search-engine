"""
The technical name of a collection, in the shape Milvus accepts.

``CollectionOfDocuments.name`` is the name of the collection in Milvus as
well - ``SemanticDBController`` hands it to the vector database unchanged -
and a Milvus collection name is an identifier, not a sentence: ASCII letters,
digits and underscores, opening with a letter or an underscore, at most 255
characters.  A name typed by a person ("Moje dokumenty z 2024 (v2)!") breaks
that rule; PostgreSQL would store it happily while Milvus refuses the
collection, so the vectors of the first upload would have nowhere to go.

:func:`clean_collection_name` therefore turns whatever was typed into such an
identifier: it folds the accented letters (``ą`` -> ``a``, ``ł`` -> ``l``),
lowercases the rest, replaces every run of characters the identifier does not
know with a single underscore and drops the underscores at both ends.  The
engine calls it before a collection is created, so the two databases always
agree on one name; the same rule is mirrored in the UI, which shows the person
what the name will be while they type it.
"""

from __future__ import annotations

import re
import unicodedata

#: Longest collection name Milvus accepts.
MILVUS_COLLECTION_NAME_MAX_LENGTH = 255

#: Characters which carry no decomposition of their own (``NFKD`` leaves the
#: ogonek, the stroke and the ligatures alone) folded to plain Latin letters.
_FOLDED_LETTERS = {
    "ą": "a",
    "ć": "c",
    "ę": "e",
    "ė": "e",
    "š": "s",
    "ž": "z",
    "ż": "z",
    "ź": "z",
    "ł": "l",
    "ń": "n",
    "ó": "o",
    "ś": "s",
    "ð": "d",
    "þ": "th",
    "ø": "o",
    "æ": "ae",
    "œ": "oe",
    "ß": "ss",
}

#: Every run of characters which are not part of an identifier becomes one
#: underscore (``[^a-z0-9_]+`` over the folded, lowercased text).
_SEPARATORS = re.compile(r"[^a-z0-9_]+")

#: Two underscores in a row are one: "a__b" and "a - b" name the same place.
_REPEATED_SEPARATORS = re.compile(r"__+")


def _fold(text: str) -> str:
    """Lowercase ``text``, undoing the accents and the letters without one.

    The decomposition comes first and once more after the lowercasing: a
    letter such as ``Ł`` has no decomposition of its own, and lowering it
    produces the ``ł`` the table of :data:`_FOLDED_LETTERS` knows.
    """
    decomposed = unicodedata.normalize("NFKD", text).lower()
    unaccented = "".join(
        char
        for char in unicodedata.normalize("NFKD", decomposed)
        if not unicodedata.combining(char)
    )
    return "".join(_FOLDED_LETTERS.get(char, char) for char in unaccented)


def clean_collection_name(
    value: object, max_length: int = MILVUS_COLLECTION_NAME_MAX_LENGTH
) -> str:
    """
    ``value`` as a collection name Milvus accepts.

    Parameters
    ----------
    value : object
        The name as it was typed; anything which is not a string is read with
        ``str`` (``None`` becomes an empty name).
    max_length : int
        Longest name to answer with, capped at
        :data:`MILVUS_COLLECTION_NAME_MAX_LENGTH`.

    Returns
    -------
    str
        Lowercase letters, digits and single underscores, opening with a
        letter or an underscore and without a trailing underscore, or ``""``
        when nothing of ``value`` survives the cleaning (the caller then
        refuses the name).
    """
    limit = min(max(int(max_length or 0), 1), MILVUS_COLLECTION_NAME_MAX_LENGTH)
    name = _REPEATED_SEPARATORS.sub(
        "_", _SEPARATORS.sub("_", _fold(str(value or "")))
    )
    name = name.strip("_")[:limit].strip("_")
    if name[:1].isdigit():
        # An identifier cannot open with a digit
        name = f"_{name}"[:limit].rstrip("_")
    return name


def is_clean_collection_name(value: object) -> bool:
    """Whether ``value`` is already a name :func:`clean_collection_name`
    would answer with unchanged - i.e. nothing had to be rewritten."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(text) and clean_collection_name(text) == text
