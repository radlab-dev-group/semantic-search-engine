"""
search.py
---------

Utility module providing high‑level search functionality built on top of
Milvus vector store, Django ORM models and optional transformer‑based
embedder/reranker models.  It defines three main controller classes:

* ``SearchQueryController`` – orchestrates creation of a user query and
  retrieval of the corresponding response.
* ``DBSemanticSearchController`` – wraps low‑level indexing and search
  operations, handling filtering, metadata queries and result
  post‑processing.
* ``DBTextSearchController`` – fetches raw text fragments from the
  relational database and formats them for display.

The module is used by the web application to answer user questions
against a collection of documents.
"""

from sse_api.data.core.knowledge_extensions import (
    lexical_query,
    intersect_filter_groups,
)

import tqdm
import json
from typing import List
import pandas as pd
from django.db.models import QuerySet

from radlab_data.text.utils import TextUtils

from sse_api.core.constants import get_logger
from sse_api.system.models import OrganisationUser

from sse_api.data.models import (
    Document,
    CollectionOfDocuments,
    QueryTemplate,
)
from sse_api.data.controllers.constants import (
    NORMALIZE_EMBEDDINGS,
    DEFAULT_MIN_SIMILARITY,
)
from sse_api.data.controllers.template import QueryTemplateController
from sse_api.data.core.context_enrichment import build_enriched_chunk_text

from sse_api.engine.models import UserQuery
from sse_api.engine.controllers.database.milvus import MilvusHandler
from sse_api.engine.database.vector_store_adapter import MilvusVectorStoreAdapter
from sse_api.engine.controllers.search.relational import DBTextSearchController
from sse_api.engine.controllers.database.relational_db import RelationalDBController
from sse_api.engine.core.config.models_config import EmbeddingModelsConfig
from sse_api.engine.core.protocols import VectorStoreProtocol
from sse_api.engine.core.diversity import (
    DEFAULT_MAX_CHUNKS_PER_DOCUMENT,
    apply_result_diversity,
)
from sse_api.engine.core.search_engine import (
    DEFAULT_DENSE_WEIGHT,
    HYBRID_CANDIDATE_POOL_FACTOR,
    DEFAULT_LEXICAL_WEIGHT,
    annotate_chunk_scores,
    cosine_scores_by_text_id,
    rrf_merge,
    prepare_documents_stats as compute_documents_stats,
    reformat_search_results_to_display as reformat_results,
    retrieval_score_scale,
)

#: Default size of the rerank candidate pool: the engine looks at least at
#: this many candidates for the cross-encoder, and at
#: ``max_results * DEFAULT_RERANK_POOL_FACTOR`` when that is more.
DEFAULT_RERANK_POOL_FACTOR = 3

#: Never fewer candidates than this, whatever the requested ``max_results``.
MIN_RERANK_POOL = 50


def default_rerank_pool(max_results: int) -> int:
    """
    Default number of candidates handed to the cross-encoder.

    A reranker only reorders what it is given, so the default window
    reaches well past the final count: a chunk which ranks 22nd after the
    fusion is still scored when the answer shows ten results.
    """
    return max(MIN_RERANK_POOL, max(max_results, 0) * DEFAULT_RERANK_POOL_FACTOR)


def _max_chunks_per_document(value) -> int:
    """
    Chunk cap of one document in the presented results, at least one.

    The cap comes from the search options and may be anything; a value
    which is not a usable integer falls back to the default of the engine.
    """
    if isinstance(value, bool) or value is None:
        return DEFAULT_MAX_CHUNKS_PER_DOCUMENT
    try:
        cap = int(value)
    except (TypeError, ValueError):
        return DEFAULT_MAX_CHUNKS_PER_DOCUMENT
    return max(cap, 1)


def _fusion_weight(value, default: float) -> float:
    """
    Weight of a leg of the fusion, ``default`` when the value is unusable.

    The weights arrive with the search options (a client, or the profile of
    a collection), so they may be anything at all; a broken weight must
    degrade to the default of the engine instead of failing the search.
    """
    if isinstance(value, bool) or value is None:
        return default
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return default
    if not 0.0 <= weight <= 1.0:
        return default
    return weight


class DBSemanticSearchController:
    """
    Controller that handles indexing of document texts into Milvus and
    executing vector‑based searches with optional metadata filtering,
    reranking and result post‑processing.
    """

    POSSIBLE_OPERATORS = ["in", "eq", "ne", "gt", "lt", "gte", "lte", "hse"]
    """
    `hse` operation --> has same elem:
     list_a = [1, 2] list_b = [2, 5, 6, 7] --> return True
     list_a = [] list_b = [2, 5, 6, 7] --> return False
     list_a = [2] list_b = [2, 5, 6, 7] --> return True
     list_a = [1, 2, 3, 5] list_b = [6, 7] --> return False
     list_a = [1, 2, 3, 5] list_b = [5] --> return True
    """

    def __init__(
        self,
        jsonl_config_path: str | None = None,
        collection_name: str | None = None,
        index_name: str | None = None,
        batch_size: int = 10,
        embedder_model: str | None = None,
        cross_encoder_model: str | None = None,
        vector_store: VectorStoreProtocol | None = None,
    ):
        """
        Initialise the controller with configuration for Milvus, embedder
        and optional reranker models.

        Parameters
        ----------
        jsonl_config_path : str | None
            Path to the JSONL configuration for Milvus collections.
        collection_name : str | None
            Name of the Milvus collection.
        index_name : str | None
            Optional name of the Milvus index to use.
        batch_size : int, default 10
            Number of documents processed per batch during indexing.
        embedder_model : str | None, optional
            Identifier of the transformer model used for embedding texts.
        cross_encoder_model : str | None, optional
            Identifier of the cross‑encoder model used for reranking.
        vector_store : VectorStoreProtocol | None, optional
            Optional protocol‑based vector store.  When supplied this object
            is used for search / ``add_texts`` instead of a raw ``MilvusHandler``.
        """
        self._logger = get_logger()

        self.batch_size = batch_size
        self.max_tokens_in_text = 508
        self._vector_store = vector_store  # Protocol-based (may be None)
        self._milvus_handler: MilvusHandler | None = (
            None  # Legacy concrete (may be None)
        )
        # The embedder's tokenizer is the model service's concern
        # (``POST /v1/truncate``); the engine keeps only the name of the
        # model it addresses there.
        self._embedder_model_name = None

        if vector_store is not None:
            # Protocol mode — no need to instantiate MilvusHandler.
            self._text_db_controller = RelationalDBController()
            self._template_controller = QueryTemplateController()
            return

        # ---------- legacy mode: create a concrete MilvusHandler ----------
        embedder_device = ""
        embedder_model_path = None
        embedder_vector_size = -1
        if embedder_model is not None and len(embedder_model):
            embedder_model_path = EmbeddingModelsConfig.get_embedder_path(
                embedder_model
            )
            embedder_vector_size = EmbeddingModelsConfig.get_embedder_vector_size(
                embedder_model
            )
            embedder_device = EmbeddingModelsConfig.get_embedder_device(
                embedder_model
            )
            self._embedder_model_name = embedder_model

        reranker_device = ""
        reranker_model_path = None
        if cross_encoder_model is not None and len(cross_encoder_model):
            reranker_model_path = EmbeddingModelsConfig.get_reranker_path(
                cross_encoder_model
            )
            reranker_device = EmbeddingModelsConfig.get_reranker_device(
                cross_encoder_model
            )

        self._milvus_handler = MilvusHandler(
            jsonl_config_path=jsonl_config_path,
            collection_name=collection_name or "",
            collection_description=collection_name or "",
            embedder_model_path=embedder_model_path,
            embedding_size=embedder_vector_size,
            index_name=index_name,
            reranker_model_path=reranker_model_path,
            embedder_device=embedder_device,
            reranker_device=reranker_device,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
        )

        self._text_db_controller = RelationalDBController()
        self._template_controller = QueryTemplateController()

    # ------------------------------------------------------------------
    # embedding-side text preparation
    # ------------------------------------------------------------------
    def _text_for_embedding(
        self,
        text: str,
        document_name: str,
        category: str | None = None,
        relative_path: str | None = None,
    ) -> str:
        """
        Text as the embedder should see it.

        The chunk is enriched with a context header (document, category,
        path and section) so that the vector carries the identity of the
        document it belongs to.  The header is bounded and never stacked
        on an already enriched text; the raw text is what gets stored,
        displayed and re-indexed.
        """
        if not text:
            return text
        return build_enriched_chunk_text(
            text,
            document_name=document_name,
            category=category,
            relative_path=relative_path,
        )

    def truncate_for_embedding(self, text: str) -> str:
        """
        Cut ``text`` to ``max_tokens_in_text`` tokens before embedding.

        The embedder's tokenizer lives with the embedder, so the cut is made
        where the model is: through ``POST /v1/truncate`` of the model service
        when it is enabled, and with the in-process backend otherwise (the
        historical behaviour of a single-host deployment).  When neither can
        count tokens the text goes through unchanged — the embedder truncates
        on its own, and an indexing call must not fail on a missing tokenizer.
        """
        truncated = self._truncate([text])
        if truncated:
            if truncated[0] != text:
                self._logger.debug(
                    "chunk truncated to %d tokens before embedding",
                    self.max_tokens_in_text,
                )
            return truncated[0]
        return text

    def _truncate(self, texts: List[str]) -> List[str] | None:
        """
        The token-exact cut of ``texts``, ``None`` when no backend can count
        tokens.  The service is preferred: its tokenizer is the tokenizer of
        the model that will really embed the texts.
        """
        from sse_api.engine.core.models.backend import build_truncate_client

        client = build_truncate_client(self._embedder_model_name)
        if client is not None:
            try:
                truncated, _was_truncated = client(texts, self.max_tokens_in_text)
                return truncated
            except Exception as exc:  # dead service: try the local backend
                self._logger.warning(
                    "Model service truncation failed (%s); using the local "
                    "backend",
                    exc,
                )

        if self._milvus_handler is not None:
            try:
                truncated, _was_truncated = (
                    self._milvus_handler.model_backend.truncate_texts(
                        texts, self.max_tokens_in_text
                    )
                )
                return truncated
            except Exception as exc:  # no local model: leave the text as is
                self._logger.warning(
                    "Local truncation unavailable (%s); the embedder will "
                    "truncate on its own",
                    exc,
                )
        return None

    @staticmethod
    def prepare_controller_for_collection(
        collection: CollectionOfDocuments, sse_engin_config_path: str
    ):
        """
        Factory method that creates a ``DBSemanticSearchController`` instance
        pre‑configured for the supplied collection.

        Parameters
        ----------
        collection : CollectionOfDocuments
            The collection for which the controller should be prepared.
        sse_engin_config_path : str
            Path to the semantic‑search engine configuration file.

        Returns
        -------
        DBSemanticSearchController
            Configured controller ready to index or search the collection.
        """
        return DBSemanticSearchController(
            jsonl_config_path=sse_engin_config_path,
            collection_name=collection.name,
            index_name=collection.embedder_index_type,
            batch_size=10,
            embedder_model=collection.model_embedder,
            cross_encoder_model=collection.model_reranker,
        )

    @staticmethod
    def from_protocol(
        vector_store: VectorStoreProtocol,
        jsonl_config_path: str | None = None,
        collection_name: str | None = None,
    ) -> "DBSemanticSearchController":
        """
        Create a protocol‑based ``DBSemanticSearchController``.

        Use this factory when you want to inject your own vector‑store
        implementation (e.g. for testing or multi‑backend support).

        Parameters
        ----------
        vector_store : VectorStoreProtocol
            Any object implementing the VectorStoreProtocol interface.
        jsonl_config_path : str | None, optional
            Passed through to ``MilvusHandler`` as fallback config.
        collection_name : str | None, optional
            Passed through to ``MilvusHandler`` as fallback config.

        Returns
        -------
        DBSemanticSearchController
            A controller that delegates all vector operations to the
            supplied protocol implementation.
        """
        return DBSemanticSearchController(
            vector_store=vector_store,
            jsonl_config_path=jsonl_config_path,
            collection_name=collection_name,
        )

    def index_texts(self, from_collection: CollectionOfDocuments) -> None:
        """
        Index all text fragments belonging to ``from_collection`` into
        Milvus.

        Parameters
        ----------
        from_collection : CollectionOfDocuments
            The source collection whose texts will be indexed.
        """
        all_doc_pages_texts = self._text_db_controller.get_all_texts_from_collection(
            from_collection
        )

        return self.index_texts_from_list(all_doc_pages_texts, from_collection)

    def index_texts_from_list(
        self, all_texts: list | QuerySet, collection: CollectionOfDocuments
    ) -> None:
        """
        Index a list (or ``QuerySet``) of ``DocumentPageText`` objects.

        Parameters
        ----------
        all_texts : list | QuerySet
            Iterable containing text objects to be indexed.
        collection : CollectionOfDocuments
            The collection to which the texts belong.
        """
        if isinstance(all_texts, QuerySet):
            all_texts = all_texts.select_related("page__document")

        batch_texts = []
        batch_metadata = []

        with tqdm.tqdm(total=len(all_texts), desc="Indexing documents") as pbar:
            for text in all_texts:
                str_text_to_index = text.text_str
                if text.text_str_clear and len(text.text_str_clear):
                    str_text_to_index = text.text_str_clear

                if len(str_text_to_index) < 10:
                    pbar.update()
                    continue

                text_metadata = {
                    "external_text_id": str(text.id),
                    "external_document_id": str(text.page.document.pk),
                    "external_collection_id": collection.pk,
                    "text_language": text.language,
                    # Both keys name the same document: ``filename`` is what
                    # older collections store and ``document_name`` what the
                    # indexing of SearchEngineCore writes, and the Milvus
                    # filter accepts either of them.
                    "filename": text.page.document.name,
                    "document_name": text.page.document.name,
                    "relative_path": text.page.document.relative_path,
                }

                document = text.page.document
                # The vector carries the context of the document; the raw
                # text stays what is stored and displayed.
                str_text_to_index = self._text_for_embedding(
                    str_text_to_index,
                    document_name=document.name,
                    category=getattr(document, "category", None),
                    relative_path=getattr(document, "relative_path", None),
                )
                str_text_to_index = self.truncate_for_embedding(str_text_to_index)

                batch_texts.append(str_text_to_index)
                batch_metadata.append(text_metadata)

                if len(batch_texts) >= self.batch_size:
                    self._milvus_handler.add_texts(
                        texts=batch_texts, metadata=batch_metadata
                    )
                    batch_texts = []
                    batch_metadata = []

                pbar.update()

            # Final batch
            if len(batch_texts) > 0:
                self._milvus_handler.add_texts(
                    texts=batch_texts, metadata=batch_metadata
                )
        return None

    def search(
        self,
        search_text: str,
        max_results: int,
        rerank_results: bool = True,
        language: str = None,
        additional_output_fields: list | None = None,
        return_with_factored_fields: bool = False,
        search_in_documents: list = None,
        relative_paths: list = None,
        min_similarity: float | None = None,
    ) -> []:
        """
        Perform a vector search in Milvus with optional metadata filters.

        Parameters
        ----------
        search_text : str
            The query string to embed and search for.
        max_results : int
            Maximum number of results to return.
        rerank_results : bool, default True
            Whether to apply the reranker model to the raw results.
        language : str, optional
            Language filter – only vectors with this language are considered.
        additional_output_fields : list | None, optional
            Extra fields to retrieve from Milvus.
        return_with_factored_fields : bool, default False
            If ``True`` the returned objects include additional factor fields.
        search_in_documents : list, optional
            List of document names to restrict the search to.
        relative_paths : list, optional
            List of relative file paths to restrict the search to.
        min_similarity : float | None, optional
            Cosine similarity cutoff. Hits scoring below this value are
            dropped. ``None`` means no cutoff.

        Returns
        -------
        list
            List of search hits returned by Milvus.
        """
        metadata_filter = {}
        if language is not None and len(language):
            metadata_filter["text_language"] = language
        if search_in_documents is not None and len(search_in_documents):
            metadata_filter["filenames"] = search_in_documents
        if relative_paths is not None and len(relative_paths):
            metadata_filter["relative_paths"] = relative_paths

        post_search_options = {
            "rerank_results": rerank_results,
            "return_with_factored_fields": return_with_factored_fields,
        }

        # ------------------------------------------------------------------
        # Protocol-based path (new): returns a flat list[dict]
        # Legacy path (old):  returns a list[list[dict]] from MilvusHandler.
        # ------------------------------------------------------------------
        if self._vector_store is not None:
            results = self._vector_store.search(
                query_text=search_text,
                max_results=max_results,
                metadata_filter=metadata_filter if metadata_filter else None,
                min_similarity=min_similarity,
            )
            # Apply reranking via protocol if requested.
            if rerank_results and results:
                results = self._vector_store.rerank(
                    search_text, results, max_results
                )
            return results

        # Legacy path — MilvusHandler returns list[list[dict]].
        milvus_search = self._milvus_handler.search(
            search_text=search_text,
            max_results=max_results,
            additional_output_fields=additional_output_fields,
            metadata_filter=metadata_filter,
            post_search_options=post_search_options,
            min_similarity=min_similarity,
        )
        return milvus_search

    def _rrf_merge(
        self,
        milvus_results,
        postgres_results,
        k=60,
        max_results=100,
        dense_weight=DEFAULT_DENSE_WEIGHT,
        lexical_weight=DEFAULT_LEXICAL_WEIGHT,
    ):
        """
        Merge results using **weighted** Reciprocal Rank Fusion.

        A thin call of :func:`sse_api.engine.core.search_engine.rrf_merge`;
        the fusion of the protocol pipeline and of this controller is one
        implementation, so a weight means the same thing on both paths.

        Parameters
        ----------
        milvus_results : list
            Results from vector search.
        postgres_results : list
            Results from text search (list of tuples (id, rank)).
        k : int, default 60
            RRF constant.
        max_results : int, default 100
            Maximum number of merged results to return.
        dense_weight : float, default 0.6
            Weight of the vector leg.
        lexical_weight : float, default 0.4
            Weight of the full-text leg.

        Returns
        -------
        tuple
            (sorted_ids, sorted_scores)
        """
        return rrf_merge(
            milvus_results,
            postgres_results,
            k=k,
            max_results=max_results,
            dense_weight=dense_weight,
            lexical_weight=lexical_weight,
        )

    def rerank_results(
        self, question_str: str, results: list, max_results: int
    ) -> list:
        """
        Rerank provided results using cross-encoder model.

        Parameters
        ----------
        question_str : str
            The query string.
        results : list
            List of dictionaries containing search hits.
        max_results : int
            Maximum number of results to return after reranking.

        Returns
        -------
        list
            Reranked and truncated list of results.
        """
        if not len(results):
            return results

        self._logger.info("Reranking %d results" % len(results))

        # Protocol-based path — delegates to vector_store protocol.
        if self._vector_store is not None:
            try:
                reranked = self._vector_store.rerank(
                    query_text=question_str,
                    results=list(results),
                    max_results=max_results,
                )
                return reranked
            except Exception as e:
                self._logger.error("Reranking failed (protocol): %s" % e)
                return results[:max_results]

        # Legacy path — MilvusHandler internals.
        formatted_results = []
        for res in results:
            formatted_results.append(
                {
                    self._milvus_handler.DB_FIELD_TEXT: self._extract_rerank_text(
                        res
                    ),
                    "original_data": res,
                }
            )

        try:
            self._milvus_handler._load_reranker_model_from_path()
            reranked_all = self._milvus_handler._rerank_search_results(
                question_str, [formatted_results]
            )

            reranked_hits = reranked_all[0]

            final_results = []
            for hit in reranked_hits:
                original_data = hit["original_data"]
                self._write_rerank_score(original_data, float(hit["score"]))
                final_results.append(original_data)

            final_results.sort(
                key=lambda item: self._read_result_score(item),
                reverse=True,
            )
            return final_results[:max_results]
        except Exception as e:
            self._logger.error("Reranking failed: %s" % e)
            return results[:max_results]

    @staticmethod
    def _extract_rerank_text(res: dict) -> str:
        """
        Extract the text to be scored by the reranker from a result item.

        Supports both the flat hit shape (``{"text_str": ...}``) and the
        nested ``get_texts`` shape (``{"result": {"text": {"text_str": ...}}}``).

        Returns an empty string when no text is found.
        """
        if "text_str" in res:
            return res["text_str"]
        inner = res.get("result") or {}
        text_info = inner.get("text") or {}
        return text_info.get("text_str", "")

    @staticmethod
    def _write_rerank_score(res: dict, score: float) -> None:
        """
        Store a reranker score on a result item, in the location the
        downstream statistics actually read.
        """
        inner = res.get("result")
        if isinstance(inner, dict) and "text" in inner:
            inner["text"]["score"] = score
        else:
            res["score"] = score

    @staticmethod
    def _read_result_score(res: dict) -> float:
        """Read back the score of a result item (nested or flat shape)."""
        inner = res.get("result")
        if isinstance(inner, dict) and "text" in inner:
            try:
                return float(inner["text"].get("score", 0.0))
            except (TypeError, ValueError):
                return 0.0
        try:
            return float(res.get("score", 0.0))
        except (TypeError, ValueError):
            return 0.0

    def search_with_options(
        self,
        question_str: str,
        search_params: dict,
        convert_to_pd: bool = False,
        reformat_to_display: bool = False,
        ignore_question_lang_detect: bool = False,
        organisation_user: OrganisationUser = None,
        collection: CollectionOfDocuments = None,
        user_query: UserQuery = None,
    ):
        """
        High‑level search method that interprets ``search_params`` (filters,
        ranking options, etc.), performs the vector search and formats the
        output.

        Sample search_params
        {
          "categories": [
            "Sport",
            "Rozrywka"
          ],
          "documents": [],
          "relative_paths": [],
          "templates": 8,
          "only_template_documents": true,
          "max_results": 40,
          "rerank_results": false,
          "lexical_only": false,
          "return_with_factored_fields": false,
          "relative_path_contains": [
            "https://cam.waw.pl"
          ]
        }

        Parameters
        ----------
        question_str : str
            The user query.
        search_params : dict
            Dictionary containing search options (categories, documents,
            templates, pagination, etc.).
        convert_to_pd : bool, default False
            If ``True`` the statistics are returned as a pandas DataFrame.
        reformat_to_display : bool, default False
            If ``True`` the detailed results are reformatted for UI display.
        ignore_question_lang_detect : bool, default False
            Skip language detection for the query.
        lexical_only : bool, default False
            Read out of ``search_params``. Answer from the full-text leg alone,
            with no embedding and no vector search; the reported score scale is
            then ``"fts"``. Takes precedence over ``hybrid_search``.
        organisation_user : OrganisationUser, optional
            The user performing the search.
        collection : CollectionOfDocuments, optional
            The collection to search within.
        user_query : UserQuery, optional
            The ``UserQuery`` instance to associate with the search.

        Returns
        -------
        tuple
            ``(results, structured_results, template_prompts)`` where
            * ``results`` is a dict with ``query``, ``stats`` and
              ``detailed_results``,
            * ``structured_results`` is a list of structured documents
              (or empty list),
            * ``template_prompts`` is a list of system prompts generated
              from matched templates.
        """

        doc_names_from_cat = []
        textual_controller = DBTextSearchController()

        use_and_operator = search_params.get("use_and_operator", False)
        if use_and_operator is None:
            use_and_operator = False

        categories = search_params.get("categories", [])
        categories = [] if categories is None else categories

        if len(categories):
            doc_names_from_cat = textual_controller.documents_names_from_categories(
                collection=collection,
                categories=categories,
                only_used_to_search=True,
            )

        # Directly given document names
        document_names = search_params.get("documents", [])
        document_names = [] if document_names is None else document_names

        # Directly given relatives paths
        relative_paths = search_params.get("relative_paths", [])
        relative_paths = [] if relative_paths is None else relative_paths

        was_filter_option = False
        # Names of documents which contains given phrase (if given)
        relative_doc_names = []
        relative_path_contains = search_params.get("relative_path_contains", [])
        if relative_path_contains is not None and len(relative_path_contains):
            relative_doc_names = (
                textual_controller.document_names_relative_path_contains(
                    collection=collection,
                    texts=relative_path_contains,
                    only_used_to_search=True,
                )
            )
            relative_doc_names = list(
                set(relative_doc_names)
                | set(
                    self.__filter_documents_based_on_metadata(
                        collection=collection,
                        metadata_filters=[
                            {"operator": "in", "field": {"path_prefixes": prefix}}
                            for prefix in relative_path_contains
                        ],
                        use_and_operator=False,
                    )
                )
            )
            was_filter_option = True
            if not len(relative_doc_names) and use_and_operator:
                return {}, {}, []

        # Names of documents which match the template (if given)
        q_document_names = []
        query_templates = self._template_controller.prepare_templates_for_user(
            organisation_user=organisation_user,
            templates=search_params.get("templates", []),
            return_only_data_connector=False,
        )
        template_prompts = []
        if len(query_templates):
            if user_query is not None:
                for template in query_templates:
                    if type(template) in [dict]:
                        continue
                    user_query.query_templates.add(template)

                    if template.system_prompt is not None and len(
                        template.system_prompt.strip()
                    ):
                        template_prompts.append(template.system_prompt)

            template_doc_names = self.__get_documents_based_on_templates(
                query_templates=query_templates,
                collection=collection,
                return_documents_names=True,
            )

            only_templates = search_params.get("only_template_documents", False)
            if only_templates:
                doc_names_from_cat = []
                document_names = []
                relative_paths = []

            was_filter_option = True
            q_document_names.extend(template_doc_names)
            if not len(q_document_names) and only_templates:
                self._logger.warning("No documents found from template")
                return {}, {}, []

            if not len(q_document_names) and use_and_operator:
                return {}, {}, []

        # Names of documents which match the metadata filter (if given)
        metadata_doc_names = []
        metadata_filters = search_params.get("metadata_filters", [])
        if metadata_filters is not None and len(metadata_filters):
            if type(metadata_filters) in [dict]:
                metadata_filters = [metadata_filters]

            metadata_doc_names = self.__filter_documents_based_on_metadata(
                collection=collection,
                metadata_filters=metadata_filters,
                use_and_operator=False,
            )
            was_filter_option = True

            if not len(metadata_doc_names) and use_and_operator:
                return {}, {}, []

        groups = search_params.get("metadata_filter_groups") or []
        if groups:
            metadata_doc_names = intersect_filter_groups(
                groups,
                lambda group: self.__filter_documents_based_on_metadata(
                    collection=collection,
                    metadata_filters=group,
                    use_and_operator=False,
                ),
            )
            was_filter_option = True
            if not metadata_doc_names:
                return {}, {}, []

        # Prepare OR/AND operator between all doc names from:
        #  - document_names
        #  - doc_names_from_cat
        #  - q_document_names
        #  - metadata_doc_names
        #  - relative_doc_names
        # At the beginning only non-empty documents names lists will be used
        filter_names_lists = []
        for doc_names_list in [
            doc_names_from_cat,
            document_names,
            q_document_names,
            metadata_doc_names,
            relative_doc_names,
        ]:
            if len(doc_names_list):
                filter_names_lists.append(doc_names_list)
        # Using non-empty lists names prepare intersection between all lists
        docs_to_search = []
        if len(filter_names_lists):
            and_or_doc_names = set(filter_names_lists[0])
            for n_list in filter_names_lists[1:]:
                if use_and_operator:
                    and_or_doc_names = set(n_list) & and_or_doc_names
                else:
                    and_or_doc_names = set(n_list) | and_or_doc_names
            docs_to_search = list(and_or_doc_names)

        # self._logger.debug(
        #     json.dumps(docs_to_search, indent=2, ensure_ascii=False)
        # )

        # When categories are selected but no documents after filtering
        if not len(docs_to_search) and len(categories):
            self._logger.warning("No documents to search!")
            return {}, {}, []

        if was_filter_option and not len(relative_paths) and not len(docs_to_search):
            self._logger.warning(
                "was_filter_option is set to True and no documents found!"
            )
            return {}, {}, []

        # The language of the question picks the text search configuration of
        # the lexical leg, and that is all it is allowed to do.  It used to
        # filter both legs by the language the chunks were indexed with, which
        # drops a question written in one language over a corpus indexed in
        # another to no results at all — and named a text search configuration
        # (``polish``) which a database does not have to carry, taking the
        # whole search down with a ProgrammingError.
        lang_str = (
            None
            if ignore_question_lang_detect
            else TextUtils.text_language(question_str)
        )

        # Call search method
        max_results = int(search_params.get("max_results", 50))
        hybrid_search = bool(search_params.get("hybrid_search", True))
        do_rerank = bool(search_params.get("rerank_results", False))
        # Run the full-text leg alone. A vector search costs an embedding of
        # the query and a round trip to the vector store; when the question is
        # literal -- an exception class, a function name, a config key -- the
        # text index answers it better and far cheaper. It wins over
        # ``hybrid_search``, because asking for both is asking to skip the
        # vectors.
        lexical_only = bool(search_params.get("lexical_only", False))
        rerank_max_results = int(
            search_params.get("rerank_max_results", default_rerank_pool(max_results))
        )
        rrf_k = int(search_params.get("rrf_k", 60))
        # Share of every leg in the fusion; the request (or the profile of
        # the collection) decides, the defaults of the engine otherwise.
        dense_weight = _fusion_weight(
            search_params.get("dense_weight"), DEFAULT_DENSE_WEIGHT
        )
        lexical_weight = _fusion_weight(
            search_params.get("lexical_weight"), DEFAULT_LEXICAL_WEIGHT
        )

        # Cosine similarity cutoff. Accept a number in [0, 1]; anything else
        # (including booleans and non-numeric values) falls back to the default.
        min_similarity = search_params.get("min_similarity", DEFAULT_MIN_SIMILARITY)
        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not (0.0 <= float(min_similarity) <= 1.0)
        ):
            self._logger.warning(
                "Invalid min_similarity=%r; falling back to default %s",
                min_similarity,
                DEFAULT_MIN_SIMILARITY,
            )
            min_similarity = DEFAULT_MIN_SIMILARITY

        # The text leg asks the same question whether it is fused with the
        # vectors or is the whole search on its own; one definition keeps the
        # two from drifting apart.
        #
        # In a hybrid search the leg reaches as far as the vector leg does:
        # a fusion ranks what both legs saw, and a text index limited to
        # ``max_results`` loses every match from that position before the
        # fusion happens, which quietly discards the identifier, the case
        # number and the name the lexical leg is good at.
        fts_max_results = max_results
        if hybrid_search:
            fts_max_results = max(
                rerank_max_results if do_rerank else max_results,
                max_results * HYBRID_CANDIDATE_POOL_FACTOR,
            )
        elif lexical_only and do_rerank:
            # A reranker only reorders what it is given, so the leg that feeds
            # it reaches past the final count the way the vector leg does.
            fts_max_results = rerank_max_results

        def full_text_search():
            return textual_controller.search_texts(
                query_str=lexical_query(question_str, search_params.get("keywords")),
                collection=collection,
                max_results=fts_max_results,
                filters={
                    "document_names": docs_to_search,
                    "relative_paths": relative_paths,
                },
                language=lang_str,
                keywords=search_params.get("keywords"),
                keywords_match=search_params.get("keywords_match", "and"),
            )

        # Prepare results to presents for user
        texts_ids = []
        texts_scores = []
        texts_similarity = None

        if lexical_only:
            postgres_results = full_text_search()
            if not len(postgres_results):
                self._logger.warning("full-text search is empty!")
                return {}, {}, []

            for text_id, rank in postgres_results:
                texts_ids.append(int(text_id))
                texts_scores.append(rank)
        else:
            milvus_max_results = max_results
            if hybrid_search and do_rerank:
                milvus_max_results = rerank_max_results
            if hybrid_search:
                milvus_max_results = max(
                    milvus_max_results,
                    max_results * HYBRID_CANDIDATE_POOL_FACTOR,
                )

            milvus_results = self.search(
                search_text=question_str,
                max_results=milvus_max_results,
                rerank_results=do_rerank if not hybrid_search else False,
                return_with_factored_fields=bool(
                    search_params.get("return_with_factored_fields", False)
                ),
                search_in_documents=docs_to_search,
                relative_paths=relative_paths,
                min_similarity=min_similarity,
            )[0]

            # The cosine similarity of a chunk is a fact about the chunk and
            # the query, not about the leg which found it, so it survives the
            # fusion: the document statistics, the reranker and the RAG
            # context keep a comparable score.  A chunk which only the text
            # index found has no cosine and stays ``None``.
            vector_similarity = cosine_scores_by_text_id(milvus_results)
            if hybrid_search:
                postgres_results = full_text_search()
                texts_ids, texts_scores = self._rrf_merge(
                    milvus_results=milvus_results,
                    postgres_results=postgres_results,
                    k=rrf_k,
                    max_results=rerank_max_results if do_rerank else max_results,
                    dense_weight=dense_weight,
                    lexical_weight=lexical_weight,
                )
            else:
                if not len(milvus_results):
                    self._logger.warning("milvus_results is empty!")
                    return {}, {}, []

                for text_res in milvus_results:
                    texts_ids.append(int(text_res["metadata"]["external_text_id"]))
                    texts_scores.append(text_res["score"])
            texts_similarity = [
                vector_similarity.get(text_id) for text_id in texts_ids
            ]
            if not any(value is not None for value in texts_similarity or []):
                # Nothing came from the vectors: report no similarity at all
                # rather than a list of nulls.
                texts_similarity = None

        if not len(texts_ids):
            self._logger.warning(
                "No results found (hybrid_search=%s)" % hybrid_search
            )
            return {}, {}, []

        postgres_docs = textual_controller.get_texts(
            texts_ids=texts_ids,
            texts_scores=texts_scores,
            surrounding_chunks=2,
            texts_similarity=texts_similarity,
        )

        if do_rerank and (hybrid_search or lexical_only):
            postgres_docs = self.rerank_results(
                question_str=question_str,
                results=postgres_docs,
                max_results=max_results,
            )

        score_scale = retrieval_score_scale(
            rerank=do_rerank, hybrid_search=hybrid_search, lexical_only=lexical_only
        )
        annotate_chunk_scores(postgres_docs, score_scale, rrf_k)

        # The order in which the results are shown is where the crowding
        # hurts, so the diversification is the last thing which happens to
        # them: a single document gets ``max_chunks_per_document`` chunks
        # and a chunk of another document a chance to be seen.  The
        # statistics are computed from the undiversified hits on purpose --
        # the mass of a document is the evidence it offers, and the cap of
        # a presentation rule says nothing about its relevance.
        diversified_docs = apply_result_diversity(
            postgres_docs,
            max_results=max_results,
            max_chunks_per_document=_max_chunks_per_document(
                search_params.get("max_chunks_per_document")
            ),
        )

        results = {
            "query": question_str,
            "score_scale": score_scale,
            "stats": self.filter_stats_to_display_results(
                doc_stats=self.prepare_documents_stats(
                    postgres_docs,
                    score_scale=score_scale,
                    rrf_k=rrf_k,
                ),
                remove_under_hits=1,
                remove_under_pages=1,
            ),
            "detailed_results": diversified_docs,
        }

        structured_results = None
        if len(query_templates):
            structured_results = self.__prepare_structured_results(
                results=postgres_docs,
                collection=collection,
                query_templates=query_templates,
            )
        if structured_results is None or not len(structured_results):
            structured_results = []
        results["structured_results"] = structured_results

        if reformat_to_display:
            results["detailed_results"] = self.reformat_search_results_to_display(
                search_results=results["detailed_results"]
            )
        if convert_to_pd:
            results["stats"] = pd.DataFrame.transpose(
                pd.DataFrame.from_dict(results["stats"])
            ).sort_values("score_weighted", ascending=False)

            ref_display = results["detailed_results"]
            if not reformat_to_display:
                ref_display = self.reformat_search_results_to_display(
                    search_results=results["detailed_results"]
                )

            results["detailed_results"] = pd.DataFrame.transpose(
                pd.DataFrame.from_dict(ref_display)
            ).sort_values("score", ascending=False)
        return results, structured_results, template_prompts

    def __filter_documents_based_on_metadata(
        self,
        collection: CollectionOfDocuments,
        metadata_filters: list,
        use_and_operator: bool,
    ) -> list[Document]:
        """
        Filter collection of documents based on metadata filters.

        Sample single metadata filters:
        [
            {
              "operator": "in",
              "field":
                "deep_labels": {
                  "0": ["kategoria"]
                }
              }
            },
            {
              "operator": "eq",
              "field": {
                  "main_category": "kategoria"
              }
            },
            {
                "operator": "lt",
                "field": {
                    "kategoria": {
                        "gdzie_wartosc": {
                            "jest_bardzo_gleboko": 100
                        }
                    }
                }
            }
        ]

        Possible operators: ["in", "eq", "ne", "gt", "lt", "gte", "lte", "hse"]

        Field may be any nested, and is stored into Document.metadata_json field.

        Parameters
        ----------
        collection : CollectionOfDocuments
            Collection to filter.
        metadata_filters : list
            List of dictionaries (single metadata filter).
        use_and_operator : bool
            Whether to combine filters with ``AND`` (True) or ``OR`` (False).

        Returns
        -------
        list[Document]
            List of filtered Documents.
        """
        if not len(metadata_filters):
            return []

        self._logger.info("Filtering documents based on metadata filters")
        self._logger.debug(
            json.dumps(metadata_filters, indent=2, ensure_ascii=False)
        )

        all_doc_names = []
        for m_d_filter in metadata_filters:
            docs_with_md_filter = (
                self.__get_documents_with_metadata_filter_expression(
                    collection=collection,
                    expression=m_d_filter,
                )
            )
            if len(docs_with_md_filter):
                all_doc_names.append([d.name for d in docs_with_md_filter])

        if not len(all_doc_names):
            self._logger.info("No documents after filtering")
            return []

        # Prepare AND operator for all_doc_names
        docs_names_and_or = set(all_doc_names[0])
        for d in all_doc_names[1:]:
            if use_and_operator:
                docs_names_and_or = set(d) & docs_names_and_or
            else:
                docs_names_and_or = set(d) | docs_names_and_or
        docs_names_and_or = list(docs_names_and_or)

        self._logger.info(
            f"Number of unique documents after "
            f"metadata filtering: {len(docs_names_and_or)}"
        )

        return docs_names_and_or

    def __get_documents_with_metadata_filter_expression(
        self, collection: CollectionOfDocuments, expression: dict
    ) -> list[Document]:
        """
        Retrieve documents from ``collection`` that satisfy a single
        ``expression`` (operator + field definition).

        Parameters
        ----------
        collection : CollectionOfDocuments
            The collection to search.
        expression : dict
            Dictionary describing the operator and field to filter on.

        Returns
        -------
        list[Document]
            Documents matching the expression.
        """
        c_docs = self._text_db_controller.get_all_documents_from_collection(
            collection=collection
        )
        filtered_documents = []
        for doc in c_docs:
            if self.__is_document_covered_with_metadata_expression(
                document=doc, expression=expression
            ):
                filtered_documents.append(doc)
        return filtered_documents

    def __is_document_covered_with_metadata_expression(
        self, document: Document, expression: dict
    ) -> bool:
        """
        Check whether a single ``document`` satisfies the provided
        ``expression``.

        Parameters
        ----------
        document : Document
            Document instance to test.
        expression : dict
            Expression containing ``operator`` and ``field``.

        Returns
        -------
        bool
            ``True`` if the document matches the expression, ``False`` otherwise.
        """
        if document.metadata_json is None or not len(document.metadata_json):
            return False

        assert self.__is__proper__expression(
            expression=expression
        ), "Expression is not valid!"

        return self.__is_properly_matched_expression_with_metadata(
            expr_operator=expression["operator"],
            expr_dict=expression["field"],
            metadata_dict=document.metadata_json,
        )

    def __is_properly_matched_expression_with_metadata(
        self, expr_operator: str, expr_dict: dict, metadata_dict: dict
    ) -> bool:
        """
        Recursively evaluate a nested metadata expression against a
        document's metadata.

        Parameters
        ----------
        expr_operator : str
            One of the supported operators (``in``, ``eq`` … ``hse``).
        expr_dict : dict
            The field definition (may be nested).
        metadata_dict : dict
            The document's ``metadata_json`` dictionary.

        Returns
        -------
        bool
            ``True`` if the expression matches, ``False`` otherwise.
        """
        for k, v in expr_dict.items():
            if k not in metadata_dict:
                return False

            if type(v) in [dict]:
                return self.__is_properly_matched_expression_with_metadata(
                    expr_operator=expr_operator,
                    expr_dict=v,
                    metadata_dict=metadata_dict[k],
                )

            return self.__check_expression_operator_value(
                expr_operator=expr_operator,
                expr_value=v,
                metadata_value=metadata_dict[k],
            )
        return False

    def __check_expression_operator_value(
        self, expr_operator: str, expr_value, metadata_value
    ) -> bool:
        """
        Evaluate a primitive comparison between ``expr_value`` and
        ``metadata_value`` according to ``expr_operator``.

        Parameters
        ----------
        expr_operator : str
            Operator name (e.g., ``in``, ``eq``).
        expr_value : Any
            Value from the filter expression.
        metadata_value : Any
            Corresponding value from the document metadata.

        Returns
        -------
        bool
            Result of the comparison.
        """
        expr_operator = expr_operator.lower().strip()
        if expr_operator == "in":
            return expr_value in metadata_value
        elif expr_operator == "eq":
            return expr_value == metadata_value
        elif expr_operator == "ne":
            return expr_value != metadata_value
        elif expr_operator == "gt":
            return expr_value > metadata_value
        elif expr_operator == "lt":
            return expr_value < metadata_value
        elif expr_operator == "ge":
            return expr_value >= metadata_value
        elif expr_operator == "le":
            return expr_value <= metadata_value
        elif expr_operator == "hse":
            # Dict is not hashable, return False if expr_value
            # or metadata_value has dict type
            if type(expr_value) in [dict] or type(metadata_value) in [dict]:
                return False
            # If expression/metadata value is not list,
            # then convert value as list(value)
            if type(expr_value) not in [list]:
                expr_value = list(expr_value)
            if type(metadata_value) not in [list]:
                metadata_value = list([metadata_value])
            # self._logger.debug(f"{expr_value} {expr_operator} {metadata_value}")
            # Check intersection size between two lists of elements
            return len(set(expr_value).intersection(set(metadata_value))) > 0
        else:
            self._logger.error(
                f"Unknown expression operator: {expr_operator} "
                f"choose one of {self.POSSIBLE_OPERATORS}"
            )
        return False

    def __is__proper__expression(self, expression: dict) -> bool:
        """
        Validate that ``expression`` contains required keys and a supported
        operator.

        Parameters
        ----------
        expression : dict
            Expression dictionary to validate.

        Returns
        -------
        bool
            ``True`` if the expression is well‑formed, ``False`` otherwise.
        """
        if None in [
            expression.get("operator", None),
            expression.get("field", None),
        ]:
            return False

        if expression["operator"] not in self.POSSIBLE_OPERATORS:
            return False

        return True

    @staticmethod
    def __prepare_structured_results(
        results: list[dict],
        collection: CollectionOfDocuments,
        query_templates: list[QueryTemplate],
    ):
        """
        Build a list of structured document dictionaries based on the first
        template that requests a structured response.

        Parameters
        ----------
        results : list[dict]
            Raw search results.
        collection : CollectionOfDocuments
            Collection from which the documents originate.
        query_templates : list[QueryTemplate]
            Templates used in the query.

        Returns
        -------
        list[dict] | None
            List of structured documents or ``None`` if no template requires it.
        """
        template_to_use = None
        for qt in query_templates:
            if qt.structured_response_if_exists:
                template_to_use = qt
                break
        if template_to_use is None:
            return None

        metadata_fields = template_to_use.structured_response_data_fields
        if metadata_fields is None or not len(metadata_fields):
            return None

        structured_docs = []
        structured_docs_ids = []
        for result in results:
            document = (
                RelationalDBController.get_document_from_col_by_name_and_rel_path(
                    collection=collection,
                    document_name=result["result"]["text"]["document_name"],
                    relative_path=result["result"]["text"]["relative_path"],
                )
            )
            if document is None or document.pk in structured_docs_ids:
                continue
            structured_docs.append(document)
            structured_docs_ids.append(document.pk)

        structured_docs_out = []
        for doc in structured_docs:
            if doc.metadata_json is None:
                continue
            struct_doc = {
                "name": doc.name,
                "path": doc.path,
                "relative_path": doc.relative_path,
            }
            for md_field in metadata_fields:
                md_val = doc.metadata_json.get(md_field, None)
                if md_val is not None:
                    struct_doc[md_field] = md_val
            if len(struct_doc) > 3:
                structured_docs_out.append(struct_doc)
        return structured_docs_out

    @staticmethod
    def get_accumulated_docs_by_rank_perc(
        results: dict, perc_rank_gen_qa: float
    ) -> list:
        """
        Return document names whose cumulative weighted score reaches the
        given percentage of the total.

        Parameters
        ----------
        results : dict
            Search results containing a ``stats`` mapping.
        perc_rank_gen_qa : float
            Target cumulative percentage (e.g., ``0.2`` for 20 %).

        Returns
        -------
        list
            Ordered list of document names.
        """
        doc_stats = results["stats"]
        sorted_doc_names = sorted(
            list(doc_stats.keys()),
            key=lambda x: (doc_stats[x]["score_weighted_scaled"]),
            reverse=True,
        )

        perc_max = perc_rank_gen_qa
        if perc_rank_gen_qa > 1:
            perc_max = float(perc_rank_gen_qa / 100)

        ret_docs = []
        accum_perc = 0.0
        for doc_name in sorted_doc_names:
            if accum_perc >= perc_max:
                break
            accum_perc += results["stats"][doc_name]["score_weighted_scaled"]
            ret_docs.append(doc_name)
        return ret_docs

    @staticmethod
    def convert_search_results_to_doc2answer(
        search_results: dict,
        which_docs: list | None,
        use_doc_names_in_response: bool = False,
    ) -> dict:
        """
        Convert raw search results into a mapping ``{document_name: [answers]}``.

        Parameters
        ----------
        search_results : dict
            Mapping of result identifiers to result dictionaries.
        which_docs : list | None
            If provided, only include results from these documents.
        use_doc_names_in_response : bool, default False
            Prefix each answer with its document name.

        Returns
        -------
        dict
            ``{document_name: [answer strings]}``.
        """
        doc2answers = {}
        for _, result in search_results.items():
            doc_name = result["document_name"]
            if (
                which_docs is not None
                and len(which_docs)
                and doc_name not in which_docs
            ):
                continue

            if doc_name not in doc2answers:
                doc2answers[doc_name] = []
            text_str = result["text_str"]
            if use_doc_names_in_response:
                text_str = f"{doc_name}: {text_str}"
            doc2answers[doc_name].append(text_str)
        return doc2answers

    @staticmethod
    def prepare_documents_stats(
        postgres_docs,
        smooth_factor: float = 0.0001,
        score_scale: str = "cosine",
        rrf_k: int = 60,
    ) -> dict:
        """
        Compute per-document statistics from a list of PostgreSQL document
        fragments.

        Thin delegation to
        :func:`sse_api.engine.core.search_engine.prepare_documents_stats`,
        kept for backwards compatibility of this controller's API.

        Parameters
        ----------
        postgres_docs : list
            List of document fragment dictionaries returned by
            ``_prepare_document_page``.
        smooth_factor : float, default 0.0001
            Floor used when scaling weighted scores.
        score_scale : str, default "cosine"
            Scale of the chunk scores inside ``postgres_docs``: ``"cosine"``,
            ``"reranker"``, ``"rrf"`` or ``"raw"``.
        rrf_k : int, default 60
            Reciprocal Rank Fusion constant used by the ``"rrf"`` scale.

        Returns
        -------
        dict
            Mapping ``{document_name: stats_dict}``.
        """
        return compute_documents_stats(
            postgres_docs,
            smooth_factor=smooth_factor,
            score_scale=score_scale,
            rrf_k=rrf_k,
        )

    @staticmethod
    def filter_stats_to_display_results(
        doc_stats: dict, remove_under_hits: int = 5, remove_under_pages: int = 3
    ) -> dict:
        """
        Filter out documents that do not meet minimal hit or page count
        thresholds.

        Parameters
        ----------
        doc_stats : dict
            Statistics dictionary produced by ``prepare_documents_stats``.
        remove_under_hits : int, default 5
            Minimum number of hits required.
        remove_under_pages : int, default 3
            Minimum number of distinct pages required.

        Returns
        -------
        dict
            Filtered statistics dictionary.
        """
        filter_result = dict()
        for doc, res in doc_stats.items():
            if (
                res["hits"] >= remove_under_hits
                and res["pages_count"] >= remove_under_pages
            ):
                filter_result[doc] = res
        return filter_result

    @staticmethod
    def reformat_search_results_to_display(
        search_results: list | dict,
    ) -> dict | list:
        """
        Transform raw search results into a UI-friendly structure that
        contains scores, context snippets and document identifiers.

        Thin delegation to
        :func:`sse_api.engine.core.search_engine.reformat_search_results_to_display`,
        kept for backwards compatibility of this controller's API.

        Parameters
        ----------
        search_results : list | dict
            Raw results as returned by ``search``.

        Returns
        -------
        dict | list
            Reformatted results ready for presentation.
        """
        return reformat_results(search_results)

    def __get_documents_based_on_templates(
        self,
        query_templates: list[QueryTemplate],
        collection: CollectionOfDocuments,
        return_documents_names: bool = False,
    ) -> list[str | Document]:
        """
        Retrieve documents that match any of the supplied ``query_templates``.

        Parameters
        ----------
        query_templates : list[QueryTemplate]
            Templates defining data‑connector constraints.
        collection : CollectionOfDocuments
            Collection from which to fetch documents.
        return_documents_names : bool, default False
            If ``True`` return only document names; otherwise return full
            ``Document`` objects.

        Returns
        -------
        list[str] | list[Document]
            List of matching document names or objects.
        """
        data_filter = {}
        for template in query_templates:
            for dc_name, dc_value in template.data_connector.items():
                data_filter[f"metadata_json__{dc_name}"] = dc_value

        # NOTE:
        # In case when no data_connector is defined, then this `filter`
        # returns all documents from database
        template_docs = Document.objects.filter(
            collection=collection, use_in_search=True, **data_filter
        )
        print("1 len(template_docs)=", len(template_docs))
        template_docs = self._template_controller.filter_documents(
            documents=template_docs, query_templates=query_templates
        )
        print("2 len(template_docs)=", len(template_docs))
        if return_documents_names:
            template_docs = [d.name for d in template_docs]
        return template_docs
