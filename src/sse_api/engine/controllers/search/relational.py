from collections import defaultdict

from sse_api.data.core.knowledge_extensions import build_fts_query

from django.contrib.postgres.search import SearchVector, SearchQuery, SearchRank
from django.db import connection
from sse_api.data.models import CollectionOfDocuments, DocumentPageText, Document
from sse_api.data.controllers.chunk_offsets import chunk_offsets_for_texts

#: The text search configuration a language code asks for, and the one a
# language which names none gets.
TEXT_SEARCH_CONFIG_BY_LANGUAGE = {"pl": "polish", "en": "english"}
DEFAULT_TEXT_SEARCH_CONFIG = "simple"

# The configurations of the connected database, read once.
_text_search_configs: set[str] | None = None


def available_text_search_configs() -> set[str]:
    """The ``pg_ts_config`` names of the connected database."""
    global _text_search_configs
    if _text_search_configs is None:
        with connection.cursor() as cursor:
            cursor.execute("SELECT cfgname FROM pg_ts_config")
            _text_search_configs = {row[0] for row in cursor.fetchall()}
    return _text_search_configs


def text_search_config(language: str | None) -> str:
    """The FTS configuration a language maps to, ``simple`` when there is none.

    ``to_tsvector('polish', ...)`` is a hard error, not an empty result: a
    database does not have to carry every configuration of the manual, and a
    missing one would take the whole lexical leg down -- and with it a hybrid
    search -- over nothing but the name of a tokenizer.
    """
    name = TEXT_SEARCH_CONFIG_BY_LANGUAGE.get(
        str(language or "").strip().lower(), DEFAULT_TEXT_SEARCH_CONFIG
    )
    if name == DEFAULT_TEXT_SEARCH_CONFIG:
        return name
    return (
        name
        if name in available_text_search_configs()
        else DEFAULT_TEXT_SEARCH_CONFIG
    )


class DBTextSearchController:
    """
    Helper controller that fetches raw text fragments from the relational
    database and builds the result structures expected by the semantic
    search controller.
    """

    def __init__(self):
        """
        Initialise the ``DBTextSearchController``.  No internal state is
        required at the moment.
        """
        pass

    def get_texts(
        self,
        texts_ids: list,
        texts_scores: list,
        surrounding_chunks: int = 0,
        texts_similarity: list | None = None,
        only_used_to_search: bool = True,
    ) -> list:
        """
        Retrieve ``DocumentPageText`` objects for the given IDs and attach
        their scores, efficiently fetching surrounding context in batches.

        Parameters
        ----------
        texts_ids : list
            List of primary keys of ``DocumentPageText`` records.
        texts_scores : list
            Corresponding relevance scores. Those are the scores which
            ordered the results (cosine, RRF or a reranker logit).
        surrounding_chunks : int, default 0
            Number of neighbouring text chunks to include as context.
        texts_similarity : list, optional
            Cosine similarity of every id, reported next to ``score``.
            Entries are ``None`` for chunks which the vector search did not
            return; the whole argument may be ``None`` as well.
        only_used_to_search : bool, default True
            Drop the chunks of the documents disabled in the search
            (``Document.use_in_search=False``), so that a deactivated
            document never appears in the results.

        Returns
        -------
        list
            List of dictionaries containing the main text and its context.
        """
        opts = {"id__in": texts_ids}
        if only_used_to_search:
            opts["page__document__use_in_search"] = True
        document_pages = list(
            DocumentPageText.objects.filter(**opts).select_related("page__document")
        )
        # Map IDs to objects to maintain order from texts_ids
        pages_map = {page.id: page for page in document_pages}
        offsets = chunk_offsets_for_texts(document_pages)

        context_map = {}
        if surrounding_chunks > 0 and document_pages:
            context_map = self._get_surrounding_chunks(
                document_pages, surrounding_chunks=surrounding_chunks
            )

        doc_results = []
        for index, (text_id, score) in enumerate(zip(texts_ids, texts_scores)):
            doc_page = pages_map.get(text_id)
            if not doc_page:
                continue
            similarity = None
            if texts_similarity is not None and index < len(texts_similarity):
                similarity = texts_similarity[index]
            doc_results.append(
                self._prepare_document_page_with_map(
                    doc_page,
                    score=float(score),
                    context_map=context_map,
                    similarity=similarity,
                )
            )
            start, end = offsets.get(text_id, (None, None))
            doc_results[-1]["result"]["text"].update(char_start=start, char_end=end)
        return doc_results

    @staticmethod
    def _get_surrounding_chunks(
        document_pages: list, surrounding_chunks: int
    ) -> dict:
        """
        Find the neighbouring chunks of every text in ``document_pages``.

        Neighbours are taken from the reading order of the whole document
        (page number, then chunk number) among chunks of the same
        ``text_chunk_type``. Readers without page metadata (txt, md, html)
        store every chunk on its own ``DocumentPage``, so looking for
        neighbours on the same page only would always return nothing.

        Returns
        -------
        dict
            ``{text_id: (left_context, right_context)}`` where both are lists
            of ``{"text_number": ..., "text_str": ...}`` ordered as in the
            document (the nearest left chunk is the last one, the nearest
            right chunk is the first one).
        """
        document_ids = {page.page.document_id for page in document_pages}
        ordered = DocumentPageText.objects.filter(
            page__document_id__in=document_ids
        ).order_by("page__document_id", "page__page_number", "text_number", "id")

        sequences = defaultdict(list)  # (document_id, chunk_type) -> [(id, tn)]
        positions = {}  # text_id -> (sequence key, index)
        for text_id, document_id, chunk_type, text_number in ordered.values_list(
            "id", "page__document_id", "text_chunk_type", "text_number"
        ):
            key = (document_id, chunk_type)
            positions[text_id] = (key, len(sequences[key]))
            sequences[key].append((text_id, text_number))

        neighbours = {}
        needed_ids = set()
        for page in document_pages:
            if page.id not in positions:
                continue
            key, index = positions[page.id]
            sequence = sequences[key]
            left = sequence[max(index - surrounding_chunks, 0) : index]
            right = sequence[index + 1 : index + 1 + surrounding_chunks]
            neighbours[page.id] = (left, right)
            needed_ids.update(text_id for text_id, _ in left + right)

        texts = dict(
            DocumentPageText.objects.filter(id__in=needed_ids).values_list(
                "id", "text_str"
            )
        )

        def as_context(chunks: list) -> list:
            return [
                {"text_number": text_number, "text_str": texts[text_id]}
                for text_id, text_number in chunks
                if text_id in texts
            ]

        return {
            text_id: (as_context(left), as_context(right))
            for text_id, (left, right) in neighbours.items()
        }

    def _prepare_document_page_with_map(
        self,
        doc_page: DocumentPageText,
        score: float,
        context_map: dict,
        similarity: float | None = None,
    ) -> dict:
        """
        Build the result dictionary using a pre-fetched context map
        (see ``_get_surrounding_chunks``).
        """
        main_text = {
            "text_id": doc_page.id,
            "document_id": doc_page.page.document_id,
            "score": score,
            "similarity": similarity,
            "document_name": doc_page.page.document.name,
            "relative_path": doc_page.page.document.relative_path,
            "page_number": doc_page.page.page_number,
            "text_number": doc_page.text_number,
            "language": doc_page.language,
            "text_str": doc_page.text_str,
        }

        left_context, right_context = context_map.get(doc_page.id, ([], []))

        return {
            "result": {
                "left_context": left_context,
                "text": main_text,
                "right_context": right_context,
            }
        }

    @staticmethod
    def get_all_categories(collection: CollectionOfDocuments):
        """
        Return the distinct categories present in ``collection``.

        Parameters
        ----------
        collection : CollectionOfDocuments
            The collection to inspect.

        Returns
        -------
        QuerySet
            Distinct category values.
        """
        categories = (
            Document.objects.filter(collection=collection)
            .values_list("category", flat=True)
            .distinct()
        )
        return categories

    @staticmethod
    def get_all_documents(collection: CollectionOfDocuments):
        """
        Return the distinct document names present in ``collection``.

        Parameters
        ----------
        collection : CollectionOfDocuments
            The collection to inspect.

        Returns
        -------
        QuerySet
            Distinct document names.
        """
        documents = (
            Document.objects.filter(collection=collection)
            .values_list("name", flat=True)
            .distinct()
        )
        return documents

    @staticmethod
    def documents_names_from_categories(
        collection: CollectionOfDocuments,
        categories: list,
        only_used_to_search: bool = True,
    ):
        """
        Retrieve document names that belong to any of the supplied
        ``categories``.

        Parameters
        ----------
        collection : CollectionOfDocuments
            The collection to query.
        categories : list
            List of category strings.
        only_used_to_search : bool, default True
            If ``True`` limit to documents marked ``use_in_search=True``.

        Returns
        -------
        QuerySet
            Document names matching the categories.
        """
        opts = {"collection": collection.pk, "category__in": categories}
        if only_used_to_search:
            opts["use_in_search"] = True
        return (
            Document.objects.filter(**opts).values_list("name", flat=True).distinct()
        )

    @staticmethod
    def document_names_relative_path_contains(
        collection: CollectionOfDocuments,
        texts: list[str],
        only_used_to_search: bool = True,
    ) -> list[str]:
        """
                Find document names whose relative path contains any of the given
                substrings.

                Parameters
                ----------
                collection : CollectionOfDocuments
                    The collection to search.
                texts : list[str]
                    Substrings to look for in ``relative_path``.
                only_used_to_search : bool, default True
                    Restrict to documents marked ``use_in_search=True``.

                Returns
        -------
                list[str]
                    Unique document names matching at least one substring.
        """
        all_doc_contains = []
        for text in texts:
            opts = {"collection": collection.pk, "relative_path__contains": text}
            if only_used_to_search:
                opts["use_in_search"] = True
            doc_contains = (
                Document.objects.filter(**opts)
                .values_list("name", flat=True)
                .distinct()
            )
            if len(doc_contains):
                all_doc_contains.extend(doc_contains)
        return list(set(all_doc_contains))

    def search_texts(
        self,
        query_str: str,
        collection: CollectionOfDocuments,
        max_results: int = 100,
        filters: dict = None,
        language: str = None,
        only_used_to_search: bool = True,
        keywords: list[str] | None = None,
        keywords_match: str = "and",
    ) -> list:
        """
        Perform a full-text search in PostgreSQL using FTS functionality.

        Parameters
        ----------
        query_str : str
            The query string to search for.
        collection : CollectionOfDocuments
            The collection to search within.
        max_results : int, default 100
            Maximum number of results to return.
        filters : dict, optional
            Additional filters (e.g., document_names, relative_paths).
        language : str, optional
            Language of the question, used only to pick the text search
            configuration of this leg (``pl`` -> ``polish``).  It never
            narrows the rows: the language a question is written in says
            nothing about the language of the chunks, and the configuration
            it names may not exist in the database at all.  A ``language``
            entry of ``filters`` is an explicit filter and still applies.
        only_used_to_search : bool, default True
            Limit to the chunks of the documents enabled in the search
            (``Document.use_in_search=True``).

        keywords : list[str], optional
            Replace query_str for FTS. Each entry is parsed as a plain query.
        keywords_match : str, default "and"
            AND between entries; "any" uses OR. No effect without keywords.

        Returns
        -------
        list
            List of tuples (text_id, rank).
        """
        opts = {"page__document__collection": collection}
        if only_used_to_search:
            opts["page__document__use_in_search"] = True
        queryset = DocumentPageText.objects.filter(**opts)

        if filters:
            if "document_names" in filters and filters["document_names"]:
                queryset = queryset.filter(
                    page__document__name__in=filters["document_names"]
                )
            if "relative_paths" in filters and filters["relative_paths"]:
                queryset = queryset.filter(
                    page__document__relative_path__in=filters["relative_paths"]
                )
            if "language" in filters and filters["language"]:
                queryset = queryset.filter(language=filters["language"])

        # Map language code to Postgres FTS config name
        lang_config = text_search_config(language)

        vector = SearchVector(
            "text_str", weight="A", config=lang_config
        ) + SearchVector("text_str_clear", weight="B", config=lang_config)

        query = build_fts_query(
            query_str, keywords, keywords_match, lang_config, SearchQuery
        )
        if keywords:
            # SearchRank is a score, not a boolean match constraint. Enforce
            # the requested AND/OR via @@ before ranking keyword candidates.
            queryset = queryset.annotate(keyword_vector=vector).filter(
                keyword_vector=query
            )

        results = (
            queryset.annotate(rank=SearchRank(vector, query))
            .filter(rank__gt=0.001)
            .order_by("-rank")[:max_results]
        )

        return [(res.id, res.rank) for res in results]
