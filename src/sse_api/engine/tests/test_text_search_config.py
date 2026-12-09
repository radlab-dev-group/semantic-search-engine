"""
test_text_search_config.py
--------------------------

The language of a question must not decide which chunks are searched.  It
picks the text search configuration of the lexical leg and nothing else: a
configuration the database does not carry degrades to ``simple`` instead of
answering a search with ``text search configuration "polish" does not
exist``, and a chunk whose indexed language differs from the language the
question is written in stays in the results.
"""

from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from sse_api.engine.controllers.search import relational

#: What a well-populated PostgreSQL carries.
CONFIGS = {"simple", "english", "polish"}


class _QuerySet:
    """A queryset which records the calls made on it and answers with rows."""

    def __init__(self, calls: list, rows: list):
        self.calls = calls
        self.rows = rows

    def filter(self, *args, **kwargs):
        self.calls.append(("filter", kwargs))
        return self

    def annotate(self, *args, **kwargs):
        self.calls.append(("annotate", kwargs))
        return self

    def order_by(self, *args):
        self.calls.append(("order_by", args))
        return self

    def __getitem__(self, item):
        self.calls.append(("slice", item))
        return self.rows


class _Manager:
    """A manager handing one queryset out, however it is filtered."""

    def __init__(self, calls: list, rows: list):
        self.queryset = _QuerySet(calls, rows)

    def filter(self, **kwargs):
        return self.queryset


def _configs(names):
    """``available_text_search_configs`` answering with ``names``."""
    return patch.object(
        relational, "available_text_search_configs", return_value=set(names)
    )


class TextSearchConfigTests(SimpleTestCase):
    def test_a_language_naming_no_configuration_is_simple(self):
        with _configs(CONFIGS) as read:
            self.assertEqual(relational.text_search_config(None), "simple")
            self.assertEqual(relational.text_search_config(""), "simple")
            self.assertEqual(relational.text_search_config("de"), "simple")
        # ``simple`` is in every database: the catalogue need not be asked.
        read.assert_not_called()

    def test_a_language_picks_its_configuration(self):
        with _configs(CONFIGS):
            self.assertEqual(relational.text_search_config("pl"), "polish")
            self.assertEqual(relational.text_search_config("EN"), "english")

    def test_a_configuration_the_database_lacks_falls_back_to_simple(self):
        with _configs(["simple"]):
            self.assertEqual(relational.text_search_config("pl"), "simple")
            self.assertEqual(relational.text_search_config("en"), "simple")


class QuestionLanguageTests(SimpleTestCase):
    """``search_texts``: what the language of the question is allowed to do."""

    def _filters_of(self, filters):
        """One search of a Polish question; the filters of its queryset."""
        calls: list = []
        manager = _Manager(calls, [SimpleNamespace(id=7, rank=0.5)])
        controller = relational.DBTextSearchController()
        with (
            patch.object(relational.DocumentPageText, "objects", manager),
            _configs(CONFIGS),
        ):
            found = controller.search_texts(
                query_str="zasady pisania zgodnie z tonem marki",
                collection=object(),
                max_results=5,
                filters=filters,
                language="pl",
            )
        self.assertEqual(found, [(7, 0.5)])
        return [
            set(kwargs)
            for name, kwargs in manager.queryset.calls
            if name == "filter"
        ]

    def test_the_language_of_the_question_does_not_narrow_the_rows(self):
        filters = self._filters_of({"document_names": ["voice-principles.md"]})
        self.assertEqual(filters, [{"page__document__name__in"}, {"rank__gt"}])

    def test_an_explicit_language_filter_still_applies(self):
        filters = self._filters_of({"language": "pl"})
        self.assertEqual(filters, [{"language"}, {"rank__gt"}])

    def test_the_language_only_picks_the_configuration(self):
        calls: list = []
        manager = _Manager(calls, [])
        controller = relational.DBTextSearchController()
        with (
            patch.object(relational.DocumentPageText, "objects", manager),
            patch.object(
                relational, "text_search_config", return_value="simple"
            ) as config,
        ):
            controller.search_texts(
                query_str="pisanie",
                collection=object(),
                max_results=5,
                language="pl",
            )
        config.assert_called_once_with("pl")
