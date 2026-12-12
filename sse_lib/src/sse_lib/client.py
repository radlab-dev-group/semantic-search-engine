"""
client.py
---------

:class:`SSEClient` - a thin, dependency-light wrapper over the SSE REST API.

``SSEClient`` knows nothing about Milvus, Django or the models: it turns Python
arguments into the HTTP calls of ``sse_api`` and the JSON answers into
small dataclasses.  The controllers of the backend stay untouched; this is just
the client side of the same contract (including its quirks, e.g. ``options``
sent as a JSON string by ``search_with_options``).
"""

from __future__ import annotations

import json
import mimetypes
import os
import threading
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from sse_lib import endpoints
from sse_lib.exceptions import (
    SSEAPIError,
    SSEAuthenticationError,
    SSEConfigError,
    SSEValueError,
)
from sse_lib.models import (
    Answer,
    Chat,
    ChatHistory,
    ChatReply,
    Collection,
    CollectionSharing,
    DocumentPreview,
    DocumentRef,
    IndexingResult,
    IndexingStatus,
    OrganisationMember,
    SearchHistory,
    SearchHistoryAnswer,
    SearchResponse,
    UploadResult,
)
from sse_lib.options import (
    DEFAULT_INDEX_TYPE,
    INDEX_TYPES,
    GenerativeOptions,
    IndexingOptions,
    OptionsLike,
    SearchOptions,
    build_options,
    chunking_payload,
    text_document,
    validate_generative,
    validate_indexing,
    validate_multi_collection_mode,
)
from sse_lib.transport import DEFAULT_TIMEOUT, Transport

ENV_API_HOST = "SSE_API_HOST"
ENV_API_TOKEN = "SSE_API_TOKEN"
ENV_API_PREFIX = "SSE_API_PREFIX"
ENV_API_LANGUAGE = "SSE_API_LANGUAGE"
ENV_API_TIMEOUT = "SSE_API_TIMEOUT"

#: ``sse_api.core.constants.AVAILABLE_LANGUAGES``.
AVAILABLE_LANGUAGES = ("pl", "en")
DEFAULT_LANGUAGE = "pl"

#: Where the server expects uploaded files to be named.
UPLOAD_FILE_FIELD = "files[]"
#: Where the server expects the input texts of ``add_and_index_texts``.
TEXTS_FIELD = "texts[]"
#: Where the server expects the uploaded per-file metadata JSON file.
FILE_METADATA_FILE_FIELD = "file_metadata_file"

FileLike = Union[str, os.PathLike, Tuple[str, Any], Tuple[str, Any, str], Any]
CollectionLike = Union[str, Collection, Mapping[str, Any]]


class SSEClient:
    """Client of the Semantic Search Engine REST API.

    ``api_host`` may be given with or without a scheme (``localhost:8271`` is
    treated as ``http``, ``search.example.com`` as ``https``).  Missing
    arguments fall back to ``SSE_API_HOST``, ``SSE_API_PREFIX``,
    ``SSE_API_TOKEN``, ``SSE_API_LANGUAGE`` and ``SSE_API_TIMEOUT``::

        from sse_lib import SSEClient, SearchOptions

        client = SSEClient("http://localhost:8271", token="...")
        response = client.search("my_docs", "policy on data retention",
                                 SearchOptions(max_results=20, rerank_results=True))
        answer = client.generate_answer(
            response.query_response_id,
            GenerativeOptions(
                generative_model="radlab/pLLama-3-8B-DPO-L",
                percentage_rank_mass=40,
            ),
        )

    With ``username``/``password`` the client logs in on the first call and
    keeps the returned token; pass ``token`` to reuse one across processes.

    ``endpoint_paths`` maps an endpoint name onto the path a deployment serves
    it under (``{"chats": "v2/conversations"}``); a caller which reads the
    paths of its API from a configuration file passes the whole table, and a
    name the table does not carry keeps its default name.

    ``percentage_rank_mass`` is part of the example on purpose: the server
    requires it in ``query_options``, and a ``GenerativeOptions`` that leaves
    it out is serialised without the key and rejected.

    When a preconfigured ``transport`` is passed, ``api_prefix``, ``timeout``,
    ``verify``, ``session``, ``headers``, ``max_retries`` and
    ``endpoint_paths`` are ignored — the transport already carries them, and
    the client does not reach inside an object it was handed.  ``token`` is
    the exception: it is applied to the given transport.
    """

    def __init__(
        self,
        api_host: Optional[str] = None,
        *,
        api_prefix: Optional[str] = None,
        token: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        token_type: Optional[str] = None,
        language: Optional[str] = None,
        timeout: Optional[float] = None,
        verify: bool = True,
        session: Any = None,
        headers: Optional[Mapping[str, str]] = None,
        max_retries: int = 2,
        default_search_options: Optional[OptionsLike] = None,
        default_indexing_options: Optional[OptionsLike] = None,
        endpoint_paths: Optional[Mapping[str, str]] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        host = _first_set(api_host, os.environ.get(ENV_API_HOST))
        if transport is None and not host:
            raise SSEConfigError(f"api_host is required (or set {ENV_API_HOST})")
        prefix = api_prefix
        if prefix is None:
            prefix = os.environ.get(ENV_API_PREFIX, endpoints.DEFAULT_API_PREFIX)
        language = (
            _first_set(language, os.environ.get(ENV_API_LANGUAGE))
            or DEFAULT_LANGUAGE
        )
        if language not in AVAILABLE_LANGUAGES:
            raise SSEValueError(
                f"language must be one of {list(AVAILABLE_LANGUAGES)}, got {language!r}"
            )
        timeout = _as_timeout(timeout)

        self.api_prefix = prefix
        self.language = language
        self.username = username
        self.password = password
        self.transport = transport or Transport(
            host or "",
            api_prefix=prefix,
            timeout=timeout,
            verify=verify,
            session=session,
            headers=headers,
            max_retries=max_retries,
            endpoints=endpoint_paths,
        )
        resolved_token = _first_set(token, os.environ.get(ENV_API_TOKEN))
        if resolved_token:
            self.transport.set_token(resolved_token, token_type)
        self._token_type = token_type
        self._refresh_token: Optional[str] = None
        self._auth_lock = threading.Lock()
        self.default_search_options = default_search_options
        self.default_indexing_options = default_indexing_options

    # --- plumbing ------------------------------------------------------------
    @property
    def base_url(self) -> str:
        """Absolute root of the API, e.g. ``http://localhost:8271/api``."""
        return self.transport.base_url

    @property
    def token(self) -> Optional[str]:
        """Token used in the ``Authorization`` header, if any."""
        return self.transport.token

    @property
    def refresh_token(self) -> Optional[str]:
        """Refresh token of an SSO login, when the answer carried one.

        A caller which keeps the session of a user stores it next to the token
        and hands it back to :meth:`refresh_access_token`; the identity
        provider rotates it, so the answer of a refresh is where the new one
        of the caller is read from.
        """
        return self._refresh_token

    def set_token(
        self, token: Optional[str], token_type: Optional[str] = None
    ) -> None:
        """Replace the token used for the subsequent calls."""
        self.transport.set_token(token, token_type or self._token_type)

    def close(self) -> None:
        """Release the underlying HTTP session."""
        self.transport.close()

    def __enter__(self) -> "SSEClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SSEClient(base_url={self.base_url!r}, language={self.language!r})"

    # --- service ---------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        """Dependency status of the server (``GET healthz``).

        Public endpoint, so this never triggers a login and works before any
        credentials are set.  Raises when the server cannot be reached, or
        answers 503 because a dependency is down (the status code is what
        probes act on); use :meth:`is_healthy` for a boolean instead of an
        exception.
        """
        body = self.transport.request("GET", endpoints.HEALTHZ)
        return body if isinstance(body, dict) else {"healthy": False}

    def is_healthy(self) -> bool:
        """Whether the server answers and every dependency is up.

        Returns ``False`` instead of raising, which is what a readiness check
        or a test ``setUpClass`` usually wants.
        """
        try:
            return bool(self.health().get("healthy"))
        except Exception:  # pylint: disable=broad-except
            return False

    def request(self, method: str, endpoint: str, **kwargs: Any) -> Any:
        """Escape hatch: call any endpoint and get the unwrapped ``body`` back.

        ``lang`` is added and the login is performed lazily, exactly as in the
        higher-level methods.
        """
        self._ensure_authenticated()
        failed_token = self.transport.token
        try:
            return self.transport.request(method, endpoint, **kwargs)
        except SSEAuthenticationError:
            if not self._can_recover_authentication:
                raise
            # One recovery at most per request.  A static token without a
            # refresh token or password is deliberately never retried.
            with self._auth_lock:
                if self.transport.token == failed_token:
                    self._recover_authentication()
            return self.transport.request(method, endpoint, **kwargs)

    def get(
        self, endpoint: str, params: Optional[Mapping[str, Any]] = None, **kwargs
    ):
        """``GET`` on an endpoint, with ``lang`` added for you."""
        return self.request(
            "GET", endpoint, params=self._with_language(params), **kwargs
        )

    def post(
        self,
        endpoint: str,
        json_body: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """``POST`` on an endpoint, with ``lang`` added for you."""
        body = dict(json_body or {})
        body.update({"lang": self.language})
        return self.request("POST", endpoint, json_body=body, **kwargs)

    # --- authentication ------------------------------------------------------
    def login(
        self, username: Optional[str] = None, password: Optional[str] = None
    ) -> str:
        """Authenticate with ``POST login`` and remember the returned token."""
        user = username or self.username
        secret = password or self.password
        if not user or not secret:
            raise SSEConfigError(
                "login() needs a username and a password (or pass token= to SSEClient)"
            )
        body = self.transport.post(
            endpoints.LOGIN,
            {"username": user, "password": secret},
            params={"lang": self.language},
        )
        token = body.get("token") if isinstance(body, dict) else None
        if not token:
            raise SSEAPIError(
                [{"message": "Login response does not contain a token"}],
                endpoint=endpoints.LOGIN,
            )
        self.set_token(str(token))
        return str(token)

    def login_url(self) -> str:
        """Keycloak/OAuth: URL that the user has to open (``POST login_url``)."""
        body = self.post(endpoints.LOGIN_URL, {})
        url = body.get("login_url") if isinstance(body, dict) else None
        if not url:
            raise SSEAPIError(
                [{"message": "login_url response has no 'login_url'"}],
                endpoint=endpoints.LOGIN_URL,
            )
        return str(url)

    def login_with_code(
        self, code: str, state: str, session_state: Optional[str] = None
    ) -> str:
        """Keycloak/OAuth: exchange an authorization ``code`` for a token."""
        payload: Dict[str, Any] = {"code": code, "state": state}
        if session_state:
            payload["session_state"] = session_state
        body = self.transport.post(endpoints.LOGIN, payload)
        self._store_oauth_tokens(body)
        return str(self.token)

    def refresh_access_token(self, refresh_token: Optional[str] = None) -> str:
        """Keycloak/OAuth: refresh the access token (``POST refresh_token``)."""
        token = refresh_token or self._refresh_token
        if not token:
            raise SSEConfigError(
                "No refresh token available; pass one or log in first"
            )
        body = self.transport.post(endpoints.REFRESH_TOKEN, {"refresh_token": token})
        self._store_oauth_tokens(body)
        return str(self.token)

    def logout(self) -> Any:
        """Keycloak/OAuth: invalidate the token server side (``POST logout``)."""
        result = self.post(endpoints.LOGOUT, {})
        self.set_token(None)
        return result

    # --- collections ---------------------------------------------------------
    def create_collection(
        self,
        name: str,
        display_name: Optional[str] = None,
        description: str = "",
        *,
        embedder: str,
        reranker: str,
        index_type: str = DEFAULT_INDEX_TYPE,
        group_name: Optional[str] = None,
        chunking: Optional[Any] = None,
        strict_chunking: Optional[bool] = None,
    ) -> Collection:
        """Create a collection (``POST new_collection``).

        ``embedder`` and ``reranker`` must be names served by the backend, see
        :meth:`list_embedders` / :meth:`list_rerankers`; ``index_type`` is one
        of :data:`sse_lib.options.INDEX_TYPES`.  The server turns ``name`` into
        an identifier Milvus accepts (lowercase letters, digits and
        underscores, at most 255 characters), so the returned collection may
        carry a cleaned name; ``Collection.name`` is the one that was stored.

        ``chunking`` declares once how the texts of the collection are split,
        ``{"max_tokens_in_chunk": 500, "number_of_overlap_tokens": 64}`` (a
        bare ``IndexingOptions`` works as well).  Indexing calls may then omit
        both keys; see :meth:`sse_lib.options.chunking_payload`.  With
        ``strict_chunking=True`` the collection refuses indexing options which
        differ from its own settings.
        """
        name = _require_text(name, "name")
        if not description or not description.strip():
            raise SSEValueError(
                "description is required by the API (it rejects empty strings)"
            )
        if index_type not in INDEX_TYPES:
            raise SSEValueError(
                f"index_type must be one of {list(INDEX_TYPES)}, got {index_type!r}"
            )
        payload: Dict[str, Any] = {
            "collection_name": name,
            "collection_display_name": display_name or name,
            "collection_description": description,
            "model_embedder": _require_text(embedder, "embedder"),
            "model_reranker": _require_text(reranker, "reranker"),
            "embedder_index_type": index_type,
        }
        if group_name:
            payload["group_name"] = group_name
        if chunking is not None:
            payload["chunking"] = chunking_payload(
                chunking, endpoint=endpoints.NEW_COLLECTION
            )
        if strict_chunking is not None:
            payload["strict_chunking"] = bool(strict_chunking)

        body = self.post(endpoints.NEW_COLLECTION, payload)
        created = body if isinstance(body, dict) else {}
        metadata: Dict[str, Any] = {}
        if isinstance(created.get("chunking"), dict):
            metadata["chunking"] = created["chunking"]
        if created.get("strict_chunking") is not None:
            metadata["strict_chunking"] = bool(created["strict_chunking"])
        # The server cleans the name into an identifier Milvus accepts (spaces,
        # accents, punctuation) and answers with the name it stored; the
        # replace() is the fallback of an engine which reports no name yet.
        stored_name = str(created.get("collection_name") or "").strip()
        return Collection.from_api(
            None,
            id=created.get("collection_id"),
            name=stored_name or name.replace(" ", "_"),
            display_name=payload["collection_display_name"],
            description=payload["collection_description"],
            metadata_json=metadata,
        )

    def set_collection_options(
        self,
        collection: CollectionLike,
        *,
        search_options: Optional[Dict[str, Any]] = None,
        generation_options: Optional[Dict[str, Any]] = None,
        generative_model: Optional[str] = None,
        temperature: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        typical_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Optional[Collection]:
        """Save the search / RAG profile of a collection (``POST set_collection_options``).

        Only the keys which are passed are changed; everything else keeps its
        value.  ``search_options`` are the hyperparameters of the search
        (``max_results``, ``hybrid_search``, ``rerank_results``,
        ``dense_weight``, ``lexical_weight``, ``rrf_k``, ``min_similarity``,
        ``max_chunks_per_document``, ...), ``generation_options`` the model and
        its sampling parameters — the six explicit keyword arguments are a
        shortcut for the keys of the same name inside ``generation_options``.

        Returns the collection read back after the change, or ``None`` when it
        is no longer visible to the user.
        """
        payload: Dict[str, Any] = {"collection_name": _name(collection)}
        if search_options is not None:
            payload["search_options"] = dict(search_options)

        merged_generation: Dict[str, Any] = dict(generation_options or {})
        for key, value in (
            ("generative_model", generative_model),
            ("temperature", temperature),
            ("repetition_penalty", repetition_penalty),
            ("top_p", top_p),
            ("top_k", top_k),
            ("typical_p", typical_p),
            ("max_new_tokens", max_new_tokens),
        ):
            if value is not None:
                merged_generation[key] = value
        if merged_generation:
            payload["generation_options"] = merged_generation

        if len(payload) == 1:
            raise SSEValueError(
                "set_collection_options needs search_options or generation_options"
            )

        self.post(endpoints.SET_COLLECTION_OPTIONS, payload)
        return self.get_collection(_name(collection))

    def update_collection(
        self,
        collection: CollectionLike,
        *,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Optional[Collection]:
        """Edit what a person reads on a collection (``POST update_collection``).

        Only the arguments which are passed are changed: ``display_name`` (the
        server refuses an empty one) and ``description`` (an empty string
        clears it).  At least one of the two has to be given.  The technical
        name is not editable — it names the collection in Milvus as well, so
        renaming it would mean recreating every vector.

        Returns the collection read back after the change, or ``None`` when it
        is no longer visible to the user.
        """
        payload: Dict[str, Any] = {"collection_name": _name(collection)}
        if display_name is not None:
            payload["collection_display_name"] = _require_text(
                display_name, "display_name"
            )
        if description is not None:
            if not isinstance(description, str):
                raise SSEValueError("description must be a string")
            payload["collection_description"] = description
        if len(payload) == 1:
            raise SSEValueError(
                "update_collection needs display_name or description"
            )

        self.post(endpoints.UPDATE_COLLECTION, payload)
        return self.get_collection(payload["collection_name"])

    def list_organisation_users(
        self, *, include_self: bool = True
    ) -> List[OrganisationMember]:
        """Active users of the caller's organisation (``GET organisation_users``)."""
        body = self.get(endpoints.ORGANISATION_USERS)
        raw_users = body.get("users") if isinstance(body, dict) else []
        members = [OrganisationMember.from_api(entry) for entry in raw_users or []]
        if not include_self:
            members = [m for m in members if not m.is_self]
        return members

    def set_collection_sharing(
        self,
        collection: CollectionLike,
        scope: str,
        *,
        permission: Optional[str] = None,
        usernames: Optional[Sequence[str]] = None,
    ) -> CollectionSharing:
        """Configure collection sharing (``POST set_collection_sharing``).

        ``scope`` is ``"private"``, ``"organisation"`` or ``"users"``;
        ``permission`` is ``"read"`` or ``"write"``.
        """
        cleaned_scope = _require_text(scope, "scope")
        if cleaned_scope not in ("private", "organisation", "users"):
            raise SSEValueError(
                f"scope must be private, organisation or users (got {scope!r})"
            )
        payload: Dict[str, Any] = {
            "collection_name": _name(collection),
            "scope": cleaned_scope,
        }
        if permission is not None:
            cleaned_perm = _require_text(permission, "permission")
            if cleaned_perm not in ("read", "write"):
                raise SSEValueError(
                    f"permission must be read or write (got {permission!r})"
                )
            payload["permission"] = cleaned_perm
        if usernames is not None:
            if isinstance(usernames, (str, bytes)):
                raise SSEValueError("usernames must be a sequence of usernames")
            payload["usernames[]"] = [
                _require_text(u, "username") for u in usernames
            ]
        body = self.post(endpoints.SET_COLLECTION_SHARING, payload)
        sharing_raw = body.get("sharing") if isinstance(body, dict) else None
        return CollectionSharing.from_api(sharing_raw)

    def list_collections(self) -> List[Collection]:
        """Collections visible to the authenticated user (``GET collections``)."""
        body = self.get(endpoints.COLLECTIONS)
        collections = body.get("collections") if isinstance(body, dict) else []
        return [Collection.from_api(entry) for entry in collections or []]

    def get_collection(self, name: str) -> Optional[Collection]:
        """One collection by name, or ``None`` when it does not exist."""
        wanted = _require_text(name, "name")
        for collection in self.list_collections():
            if collection.name == wanted:
                return collection
        return None

    def collection_exists(self, name: str) -> bool:
        """Whether a collection with this name is visible to the user."""
        return self.get_collection(name) is not None

    def rate_knowledge(
        self, collection: CollectionLike, document: str, quality: str
    ) -> Dict[str, Any]:
        """Cast a knowledge-quality vote on a document (``POST update_knowledge_quality``).

        ``quality`` is ``"good"`` or ``"bad"``; the server keeps a monotonic
        counter per document, so the same vote delivered twice does not roll
        the counter back.
        """
        payload = {
            "collection_name": _name(collection),
            "document_name": _require_text(document, "document"),
            "quality": _require_text(quality, "quality"),
        }
        body = self.post(endpoints.UPDATE_KNOWLEDGE_QUALITY, payload)
        return body if isinstance(body, dict) else {}

    def list_categories(self, collection: CollectionLike) -> List[str]:
        """Distinct categories of a collection (``GET categories``)."""
        body = self.get(endpoints.CATEGORIES, {"collection_name": _name(collection)})
        categories = body.get("categories") if isinstance(body, dict) else []
        return list(categories or [])

    def list_documents(
        self, collection: CollectionLike, with_disabled: bool = False
    ) -> List[str]:
        """Document names of a collection (``GET documents``).

        The server lists the documents which take part in the search; set
        ``with_disabled`` to get the deactivated ones in the answer too.
        :meth:`list_document_details` returns the same documents together with
        their identifiers and flags.
        """
        params: Dict[str, Any] = {"collection_name": _name(collection)}
        if with_disabled:
            params["with_disabled"] = "true"
        body = self.get(endpoints.DOCUMENTS, params)
        documents = body.get("documents") if isinstance(body, dict) else []
        return [
            entry.get("name") if isinstance(entry, dict) else entry
            for entry in documents or []
        ]

    def list_document_details(self, collection: CollectionLike) -> List[DocumentRef]:
        """Documents with their ``id`` and ``use_in_search`` flag.

        ``GET documents`` serves those two only in its ``with_disabled`` view,
        which is also the only way to see documents that were excluded from the
        search.  The identifiers go straight into ``document_ids[]`` of
        :meth:`delete_documents` or :meth:`set_documents_use_in_search`.
        """
        body = self.get(
            endpoints.DOCUMENTS,
            {"collection_name": _name(collection), "with_disabled": "true"},
        )
        documents = body.get("documents") if isinstance(body, dict) else []
        return [DocumentRef.from_api(entry) for entry in documents or []]

    def document_content(
        self,
        collection: CollectionLike,
        document: Optional[Union[int, str]] = None,
        *,
        from_page: Optional[int] = None,
        max_pages: Optional[int] = None,
        chunk_type: Optional[str] = None,
        text_id: Optional[int] = None,
    ) -> DocumentPreview:
        """Whole text of one document (``GET document_content``).

        ``document`` is the name of a document or its identifier; the text is
        read from the chunks the document was indexed with, so neither the
        original file nor the vector database is needed.  ``chunk_type`` asks
        for a concrete form of the text (``clear_texts``, ``raw_text``, ...),
        by default the newest one.  Long documents are served in a window of
        pages: read :attr:`DocumentPreview.next_page` while
        :attr:`DocumentPreview.truncated` is set.
        """
        params: Dict[str, Any] = {"collection_name": _name(collection)}
        if isinstance(document, int):
            params["document_id"] = document
        elif document is not None:
            params["document_name"] = document
        if text_id is not None:
            params["text_id"] = _as_identifier(text_id)
        elif document is None:
            raise SSEValueError("document or text_id is required")
        if from_page is not None:
            params["from_page"] = from_page
        if max_pages is not None:
            params["max_pages"] = max_pages
        if chunk_type is not None:
            params["chunk_type"] = chunk_type
        body = self.get(endpoints.DOCUMENT_CONTENT, params)
        return DocumentPreview.from_api(body)

    def list_question_templates(self) -> Dict[str, List[Dict[str, Any]]]:
        """Query templates grouped by their template collection (``GET``)."""
        body = self.get(endpoints.QUESTION_TEMPLATES)
        templates = body.get("templates") if isinstance(body, dict) else {}
        return dict(templates or {})

    def list_filter_options(self) -> Dict[str, Any]:
        """Metadata used to build filter drop-downs (``GET filter_options``)."""
        body = self.get(endpoints.FILTER_OPTIONS)
        return dict(body or {})

    # --- indexing ------------------------------------------------------------
    def upload_files(
        self,
        collection: CollectionLike,
        files: Union[FileLike, Sequence[FileLike]],
        *,
        indexing_options: Optional[OptionsLike] = None,
        file_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
        file_metadata_file: Optional[FileLike] = None,
        **indexing_kwargs: Any,
    ) -> UploadResult:
        """Upload and index files (``POST upload_and_index_files``).

        ``files`` accepts paths, file objects or ``(name, content)`` /
        ``(name, content, content_type)`` tuples; ZIP archives are extracted by
        the server.  Chunking/cleaning is configured with
        :class:`sse_lib.options.IndexingOptions` (or plain keyword arguments);
        chunk size and overlap left out are taken from the collection.
        ``file_metadata`` maps each ordinary file name to ``category`` (string)
        and ``options`` (document metadata object). ZIP contents are not mapped.
        Omit it to keep the legacy reader metadata and directory categories.

        ``file_metadata_file`` carries the same mapping as a UTF-8 JSON file:
        a path, file object, ``bytes`` or ``(name, content[, content_type])``
        tuple. The name must end with ``.json``; bytes and unnamed file objects
        are sent as ``metadata.json``. This argument is mutually exclusive
        with ``file_metadata``. The engine validates the file without indexing it.
        """
        options = self._build_options(
            IndexingOptions,
            self.default_indexing_options,
            indexing_options,
            indexing_kwargs,
        )
        # Checked before any file handle is opened: the server refuses these
        # two as null, so there is nothing to upload until they are set.
        validate_indexing(options, endpoint=endpoints.UPLOAD_AND_INDEX_FILES)
        data = {
            "collection_name": _name(collection),
            "indexing_options": options.to_json(),
            "lang": self.language,
        }
        if file_metadata is not None and file_metadata_file is not None:
            raise SSEValueError(
                "file_metadata and file_metadata_file are mutually exclusive"
            )
        if file_metadata is not None:
            if not isinstance(file_metadata, Mapping):
                raise SSEValueError("file_metadata must be a mapping")
            try:
                data["file_metadata"] = json.dumps(
                    dict(file_metadata), allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise SSEValueError(
                    "file_metadata must contain JSON values"
                ) from exc
        prepared, opened = _prepare_files(files)
        try:
            if file_metadata_file is not None:
                prepared.append(
                    (
                        FILE_METADATA_FILE_FIELD,
                        _prepare_metadata_file(file_metadata_file, opened),
                    )
                )
            body = self.request(
                "POST",
                endpoints.UPLOAD_AND_INDEX_FILES,
                data=data,
                files=prepared,
            )
        finally:
            for handle in opened:
                handle.close()
        return UploadResult.from_api(body)

    def index_documents(
        self,
        collection: CollectionLike,
        documents: Union[
            str, Mapping[str, Any], Sequence[Union[str, Mapping[str, Any]]]
        ],
        *,
        indexing_options: Optional[OptionsLike] = None,
        name: Optional[str] = None,
        category: str = "",
        options: Optional[Dict[str, Any]] = None,
        **indexing_kwargs: Any,
    ) -> IndexingResult:
        """Index raw texts (``POST add_and_index_texts``).

        Every element is either a plain string - wrapped by
        :func:`sse_lib.options.text_document` with the given ``name``,
        ``category`` and metadata ``options`` - or an already prepared document
        dictionary (``filepath``, ``relative_filepath``, ``category``,
        ``pages``).
        """
        resolved = self._build_options(
            IndexingOptions,
            self.default_indexing_options,
            indexing_options,
            indexing_kwargs,
        )
        validate_indexing(resolved, endpoint=endpoints.ADD_AND_INDEX_TEXTS)
        payload = {
            "collection_name": _name(collection),
            TEXTS_FIELD: [
                (
                    text_document(
                        entry,
                        name=name,
                        category=category,
                        options=options,
                    )
                    if isinstance(entry, str)
                    else dict(entry)
                )
                for entry in _as_sequence(documents)
            ],
            "indexing_options": resolved.to_dict(),
        }
        body = self.post(endpoints.ADD_AND_INDEX_TEXTS, payload)
        return IndexingResult.from_api(body)

    def indexing_status(
        self,
        collection: Optional[CollectionLike] = None,
        *,
        job_id: Optional[int] = None,
    ) -> IndexingStatus:
        """Progress of an indexing job or of a collection (``GET``).

        ``job_id`` reports one indexing request; ``collection`` the newest
        request of the collection together with the documents which are still
        waiting for their embeddings.  Exactly one of the two is needed;
        ``sse_lib`` is the client of the ``sse_api`` backend, where the route
        is registered in ``data/urls.py``.
        """
        """Progress of an indexing job or of a collection (``GET``).

        ``job_id`` reports one indexing request; ``collection`` the newest
        request of the collection together with the documents which are still
        waiting for their embeddings.  Exactly one of the two is needed.
        """
        params: Dict[str, Any] = {}
        if job_id is not None:
            params["job_id"] = _as_identifier(job_id)
        elif collection is not None:
            params["collection_name"] = _name(collection)
        else:
            raise SSEValueError(
                "indexing_status needs a job_id or a collection name"
            )
        body = self.get(endpoints.INDEXING_STATUS, params)
        return IndexingStatus.from_api(body)

    # --- deleting content ----------------------------------------------------
    def delete_texts(
        self,
        collection: CollectionLike,
        chunk_ids: Union[int, Sequence[int]],
    ) -> Dict[str, Any]:
        """Delete text chunks (``POST delete_texts``).

        Removes the chunks from the relational database and their embeddings
        from Milvus.  The answer reports the removed rows (``deleted``), the
        removed embeddings (``deleted_vectors``) and the ``chunk_ids`` the
        backend could not find (``not_found``).
        """
        ids = [_as_identifier(chunk_id) for chunk_id in _as_sequence(chunk_ids)]
        if not ids:
            raise SSEValueError("chunk_ids cannot be empty")
        body = self.post(
            endpoints.DELETE_TEXTS,
            {"collection_name": _name(collection), "chunk_ids[]": ids},
        )
        return dict(body or {})

    def delete_documents(
        self,
        collection: CollectionLike,
        documents: Optional[Union[str, Sequence[str]]] = None,
        document_ids: Optional[Union[int, Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Delete whole documents with their pages and chunks
        (``POST delete_documents``).

        Documents are addressed by their names (as served by
        :meth:`list_documents`) and/or by their ids; at least one of them has
        to be given.  The embeddings of the removed texts are removed from
        Milvus as well.
        """
        names = [
            _require_text(name, "document name") for name in _as_sequence(documents)
        ]
        ids = [
            _as_identifier(document_id) for document_id in _as_sequence(document_ids)
        ]
        if not names and not ids:
            raise SSEValueError(
                "documents (names) or document_ids have to be given to delete them"
            )
        payload: Dict[str, Any] = {"collection_name": _name(collection)}
        if names:
            payload["documents[]"] = names
        if ids:
            payload["document_ids[]"] = ids
        body = self.post(endpoints.DELETE_DOCUMENTS, payload)
        return dict(body or {})

    def delete_collection(self, collection: CollectionLike) -> Dict[str, Any]:
        """Delete the collection, all of its documents, pages, chunks and
        embeddings (``POST delete_collection``).

        Only the owner of the collection may delete it; a collection which is
        merely shared with the groups of the user is reported as not found.
        """
        body = self.post(
            endpoints.DELETE_COLLECTION, {"collection_name": _name(collection)}
        )
        return dict(body or {})

    # --- visibility in the search --------------------------------------------
    def set_documents_use_in_search(
        self,
        collection: CollectionLike,
        documents: Optional[Union[str, Sequence[str]]] = None,
        document_ids: Optional[Union[int, Sequence[int]]] = None,
        use_in_search: bool = False,
    ) -> Dict[str, Any]:
        """Enable or disable documents in the search
        (``POST set_documents_use_in_search``).

        Documents are addressed by their names (as served by
        :meth:`list_documents`) and/or by their ids; at least one of them has
        to be given.  Disabling sets ``use_in_search=False`` on them and
        deactivates their vectors in Milvus (their ``is_active`` flag): the
        chunks stop being returned by the search, but nothing is removed —
        the texts and the embeddings stay in both databases, so
        :meth:`activate_documents` brings them back without any re-indexing,
        and the state is consistent for every consumer of the collection.

        Only the owner of the collection may change its documents.  The answer
        reports how many documents and vectors were changed
        (``updated_documents`` / ``updated_vectors``) and which names/ids were
        not found (``not_found``).
        """
        names = [
            _require_text(name, "document name") for name in _as_sequence(documents)
        ]
        ids = [
            _as_identifier(document_id) for document_id in _as_sequence(document_ids)
        ]
        if not names and not ids:
            raise SSEValueError(
                "documents (names) or document_ids have to be given to change them"
            )
        payload: Dict[str, Any] = {
            "collection_name": _name(collection),
            "use_in_search": bool(use_in_search),
        }
        if names:
            payload["documents[]"] = names
        if ids:
            payload["document_ids[]"] = ids
        body = self.post(endpoints.SET_DOCUMENTS_USE_IN_SEARCH, payload)
        return dict(body or {})

    def deactivate_documents(
        self,
        collection: CollectionLike,
        documents: Optional[Union[str, Sequence[str]]] = None,
        document_ids: Optional[Union[int, Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Exclude documents from the search (``use_in_search=False``)."""
        return self.set_documents_use_in_search(
            collection,
            documents=documents,
            document_ids=document_ids,
            use_in_search=False,
        )

    def activate_documents(
        self,
        collection: CollectionLike,
        documents: Optional[Union[str, Sequence[str]]] = None,
        document_ids: Optional[Union[int, Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Include documents in the search again (``use_in_search=True``)."""
        return self.set_documents_use_in_search(
            collection,
            documents=documents,
            document_ids=document_ids,
            use_in_search=True,
        )

    # --- search & generation -------------------------------------------------
    def search(
        self,
        collection: CollectionLike,
        query: str,
        options: Optional[OptionsLike] = None,
        *,
        collection_names: Optional[Sequence[str]] = None,
        multi_collection_mode: Optional[str] = None,
        ignore_question_lang_detect: bool = False,
        **search_kwargs: Any,
    ) -> SearchResponse:
        """Run a (hybrid) search (``POST search_with_options``).

        ``collection`` is one collection (a name, a :class:`Collection` or a
        mapping with ``name``) or a **sequence of them**; ``collection_names``
        names the same selection explicitly and wins over it.  A selection of
        several collections is sent as ``collection_names[]`` with
        ``multi_collection_mode`` — the server merges the hits and tags every
        one of them with its collection (see the ``collection_*`` fields of
        :class:`sse_lib.models.SearchHit`).

        ``options`` is a :class:`sse_lib.options.SearchOptions` or a dict; any
        single option can also be passed as a keyword argument, e.g.
        ``client.search("docs", "query", max_results=20, hybrid_search=True)``.
        ``multi_collection_mode`` may come from the argument, from
        ``SearchOptions`` or from a plain key of the options mapping; the
        default of the server (``global_limit``) applies when none is given.
        The returned :class:`sse_lib.models.SearchResponse` carries the
        ``query_response_id`` needed by :meth:`generate_answer`.
        """
        if not query or not str(query).strip():
            raise SSEValueError("query cannot be empty")
        search_options = self._build_options(
            SearchOptions, self.default_search_options, options, search_kwargs
        )
        names, mode = _collection_scope(
            collection,
            collection_names=collection_names,
            multi_collection_mode=multi_collection_mode,
            options_dict=search_options.to_dict(),
        )
        payload: Dict[str, Any] = {"query_str": str(query)}
        if len(names) > 1 or collection_names or mode is not None:
            payload["collection_names"] = names
            if mode is not None:
                payload["multi_collection_mode"] = mode
        else:
            # A single collection keeps the historical request shape.
            payload["collection_name"] = names[0]
        # The view calls json.loads() on this field - it must be a string.
        payload["options"] = search_options.to_json()
        if ignore_question_lang_detect:
            payload["ignore_question_lang_detect"] = True

        body = self.post(endpoints.SEARCH_WITH_OPTIONS, payload)
        return SearchResponse.from_api(body)

    def generate_answer(
        self,
        query_response_id: int,
        options: Optional[OptionsLike] = None,
        *,
        query_instruction: str = "",
        system_prompt: Optional[str] = None,
        **generation_kwargs: Any,
    ) -> Answer:
        """Generate a RAG answer for a stored search (``POST generative_answer``).

        ``query_response_id`` comes from :meth:`search` (or from a chat
        message state).  ``options`` is a
        :class:`sse_lib.options.GenerativeOptions` or a dict.
        """
        if query_response_id is None:
            raise SSEValueError("query_response_id is required")
        generation = self._build_options(
            GenerativeOptions, None, options, generation_kwargs
        )
        # Only here, not for chat: `generative_answer` validates query_options
        # with generation_options (model and percentage_rank_mass mandatory),
        # while add_user_message accepts any object.
        validate_generative(generation, endpoint=endpoints.GENERATIVE_ANSWER)
        payload: Dict[str, Any] = {
            "query_response_id": query_response_id,
            "query_options": generation.to_json(),
        }
        if query_instruction:
            payload["query_instruction"] = query_instruction
        if system_prompt:
            payload["system_prompt"] = system_prompt

        body = self.post(endpoints.GENERATIVE_ANSWER, payload)
        return Answer.from_api(body)

    def generative_answer_with_citations(
        self,
        query_response_id: int,
        options: Optional[OptionsLike] = None,
        *,
        query_instruction: str = "",
        system_prompt: Optional[str] = None,
        **generation_kwargs: Any,
    ) -> Answer:
        """Generate an answer with numbered sources for a stored search.

        Uses SSE's ``generative_answer`` endpoint, which delegates to the
        dedicated router endpoint when numbering is enabled. The returned
        :class:`Answer` exposes the source map in ``citations``.
        All arguments follow :meth:`generate_answer`; numbering is always on.
        """
        generation_kwargs["system_prompt_with_enumerated_documents"] = True
        return self.generate_answer(
            query_response_id,
            options,
            query_instruction=query_instruction,
            system_prompt=system_prompt,
            **generation_kwargs,
        )

    def rewrite_query(
        self,
        query: str,
        *,
        generative_model: str,
        historical_messages: Optional[Sequence[Mapping[str, str]]] = None,
    ) -> str:
        """Return a standalone retrieval query (``POST rewrite_query``).

        History consists of chronological ``{user, assistant}`` turns.
        This call does not search documents or save a chat. The model must
        be available through SSE's configured LLM router.
        """
        for value, name in (
            (query, "query"),
            (generative_model, "generative_model"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise SSEValueError(f"{name} must be nonempty text")
        if historical_messages is None:
            historical_messages = []
        if not isinstance(historical_messages, (list, tuple)):
            raise SSEValueError("historical_messages must be a sequence of turns")
        history = []
        for turn in historical_messages:
            if (
                not isinstance(turn, Mapping)
                or set(turn) != {"user", "assistant"}
                or not all(isinstance(value, str) for value in turn.values())
            ):
                raise SSEValueError(
                    "Each history turn needs user and assistant text"
                )
            history.append(dict(turn))
        body = self.post(
            endpoints.REWRITE_QUERY,
            {
                "query_str": query,
                "generative_model": generative_model,
                "historical_messages": history,
            },
        )
        rewritten = body.get("rewritten_query") if isinstance(body, dict) else None
        if not isinstance(rewritten, str) or not rewritten.strip():
            raise SSEAPIError(
                [{"message": "Rewrite response has no nonempty rewritten_query"}],
                endpoint=endpoints.REWRITE_QUERY,
            )
        return rewritten

    def rate_answer(
        self,
        answer_response_id: int,
        rate_value: int,
        rate_value_max: int,
        comment: Optional[str] = None,
    ) -> None:
        """Rate a generated answer (``POST rate_generative_answer``)."""
        payload: Dict[str, Any] = {
            "answer_response_id": answer_response_id,
            "rate_value": rate_value,
            "rate_value_max": rate_value_max,
        }
        if comment is not None:
            payload["rate_comment"] = comment
        self.post(endpoints.RATE_GENERATIVE_ANSWER, payload)

    def list_search_history(
        self,
        collection: Optional[CollectionLike] = None,
        *,
        query_response_id: Optional[int] = None,
    ) -> List[SearchHistory]:
        """Fetch search history of the authenticated user (``GET search_history``).

        Optionally filtered by ``collection``.  ``query_response_id`` asks the
        server for one stored query, which is what :meth:`get_search_history`
        does on a single entry; here the answer stays a list.
        """
        params: Dict[str, Any] = {}
        if collection is not None:
            params["collection_name"] = _name(collection)
        if query_response_id is not None:
            params["query_response_id"] = _as_identifier(query_response_id)
        body = self.get(endpoints.SEARCH_HISTORY, params or None)
        history = body.get("history") if isinstance(body, dict) else []
        return [SearchHistory.from_api(entry) for entry in history or []]

    def get_search_history(self, query_response_id: int) -> SearchHistory:
        """Fetch a specific search history entry by ID (``GET get_search_history``)."""
        if query_response_id is None:
            raise SSEValueError("query_response_id is required")
        body = self.get(
            endpoints.GET_SEARCH_HISTORY,
            {"query_response_id": int(query_response_id)},
        )
        return SearchHistory.from_api(body)

    def delete_search_history(
        self,
        query_ids: Optional[Union[int, Sequence[int]]] = None,
        query_response_ids: Optional[Union[int, Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Delete stored queries of the user (``POST delete_search_history``).

        Entries are addressed with the identifiers served by
        :meth:`list_search_history` / :meth:`get_search_history`: either the
        ``query_id`` of the query or the ``query_response_id`` of its response.
        At least one of them has to be given, a single id or a list of ids.
        The responses, the generated answers and the RAG states of the chats
        which reference the queries are removed with them; nothing of the
        collections themselves is touched.  The answer reports how many rows
        disappeared (``deleted``) and which ids were not found (``not_found``).
        """
        ids = [_as_identifier(query_id) for query_id in _as_sequence(query_ids)]
        response_ids = [
            _as_identifier(query_response_id)
            for query_response_id in _as_sequence(query_response_ids)
        ]
        if not ids and not response_ids:
            raise SSEValueError(
                "either query_ids or query_response_ids has to be given"
            )
        payload: Dict[str, Any] = {}
        if ids:
            payload["query_ids[]"] = ids
        if response_ids:
            payload["query_response_ids[]"] = response_ids
        body = self.post(endpoints.DELETE_SEARCH_HISTORY, payload)
        return dict(body or {})

    def list_generative_models(self) -> Dict[str, Any]:
        """Active generative models and their hosts (``GET generative_models``)."""
        body = self.get(endpoints.GENERATIVE_MODELS)
        return dict(body or {})

    def list_embedders(self) -> List[str]:
        """Names of the embedders configured on the server (``GET embedders``)."""
        body = self.get(endpoints.EMBEDDERS)
        models = body.get("models") if isinstance(body, dict) else []
        return list(models or [])

    def list_rerankers(self) -> List[str]:
        """Names of the rerankers configured on the server (``GET rerankers``)."""
        body = self.get(endpoints.RERANKERS)
        models = body.get("models") if isinstance(body, dict) else []
        return list(models or [])

    def embedders_info(self) -> List[Dict[str, Any]]:
        """Embedders with their ``vector_size`` and ``max_model_length``.

        ``max_model_length`` is the largest single input text of the embedder,
        in tokens - the ceiling for ``max_tokens_in_chunk`` of a collection.
        """
        body = self.get(endpoints.EMBEDDERS)
        models = body.get("models_info") if isinstance(body, dict) else []
        return [dict(model) for model in models or [] if isinstance(model, dict)]

    def rerankers_info(self) -> List[Dict[str, Any]]:
        """Rerankers with their ``max_model_length``.

        For a reranker the limit is shared by the ``query + text`` pair, so a
        chunk which fits the embedder may still be truncated while reranking.
        """
        body = self.get(endpoints.RERANKERS)
        models = body.get("models_info") if isinstance(body, dict) else []
        return [dict(model) for model in models or [] if isinstance(model, dict)]

    # --- chat ----------------------------------------------------------------
    def new_chat(
        self,
        collection: Optional[CollectionLike] = None,
        *,
        collection_names: Optional[Sequence[str]] = None,
        multi_collection_mode: Optional[str] = None,
        options: Optional[OptionsLike] = None,
        chat_options: Optional[OptionsLike] = None,
        search_options: Optional[OptionsLike] = None,
    ) -> Chat:
        """Open a new chat (``POST new_chat``).

        ``collection`` (a collection or a sequence of them) and
        ``collection_names`` scope the chat to one or several collections; the
        server saves the selection on the chat and a later message which names
        nothing keeps searching it.  ``multi_collection_mode`` chooses the
        aggregation (``per_collection`` / ``global_limit``).

        ``options`` configures generation, ``chat_options`` the switches of
        :class:`sse_lib.options.ChatOptions`, ``search_options`` the retrieval
        used to answer; all of them are sent as JSON objects (not strings
        here).  The server reads generation settings and switches from a single
        ``options`` dictionary, so the first two are merged into it.
        """
        payload: Dict[str, Any] = {}
        names, mode = _collection_scope(
            collection,
            collection_names=collection_names,
            multi_collection_mode=multi_collection_mode,
            options_dict=_plain_options(search_options),
        )
        if names:
            payload["collection_names"] = names
            if mode is not None:
                payload["multi_collection_mode"] = mode
        combined = _plain_options(options)
        combined.update(_plain_options(chat_options))
        if combined:
            payload["options"] = combined
        if search_options:
            payload["search_options"] = _search_options_dict(
                search_options, self.default_search_options
            )
        body = self.post(endpoints.NEW_CHAT, payload)
        return Chat.from_api(body)

    def send_chat_message(
        self,
        chat_id: int,
        message: str,
        options: Optional[OptionsLike] = None,
        *,
        chat_options: Optional[OptionsLike] = None,
        collection: Optional[CollectionLike] = None,
        collection_names: Optional[Sequence[str]] = None,
        multi_collection_mode: Optional[str] = None,
        search_options: Optional[OptionsLike] = None,
        system_prompt: Optional[str] = None,
        **generation_kwargs: Any,
    ) -> ChatReply:
        """Add a user message and get the assistant reply (``add_user_message``).

        ``options`` holds the generation options; single values may be passed
        as keyword arguments (``GenerativeOptions`` semantics).
        ``chat_options`` holds the switches of the chat pipeline
        (:class:`sse_lib.options.ChatOptions`) and lands in the same
        ``options`` dictionary as the generation settings.

        The collection is optional here: an explicit ``collection`` (a
        collection or a sequence of them) or ``collection_names`` runs this
        message in that scope, while omitting both keeps the scope the chat was
        created with — ``collection_name`` is then not sent at all, so the
        server does not read the omission as "a blank scope".
        """
        if chat_id is None:
            raise SSEValueError("chat_id is required")
        if not message or not str(message).strip():
            raise SSEValueError("message cannot be empty")
        combined = self._build_options(
            GenerativeOptions, None, options, generation_kwargs
        ).to_dict()
        combined.update(_plain_options(chat_options))
        names, mode = _collection_scope(
            collection,
            collection_names=collection_names,
            multi_collection_mode=multi_collection_mode,
            options_dict=_plain_options(search_options),
        )
        payload: Dict[str, Any] = {
            "chat_id": chat_id,
            "user_message": str(message),
            "options": combined,
        }
        if names:
            payload["collection_names"] = names
            if mode is not None:
                payload["multi_collection_mode"] = mode
        if search_options:
            payload["search_options"] = _search_options_dict(
                search_options, self.default_search_options
            )
        if system_prompt:
            payload["system_prompt"] = system_prompt

        body = self.post(endpoints.ADD_USER_MESSAGE, payload)
        return ChatReply.from_api(body)

    def save_chat(self, chat_id: int, read_only: bool = True) -> str:
        """Mark a chat as saved (``POST save_chat``) and return its hash."""
        body = self.post(
            endpoints.SAVE_CHAT, {"chat_id": chat_id, "read_only": bool(read_only)}
        )
        chat_hash = body.get("chat_hash") if isinstance(body, dict) else None
        return str(chat_hash) if chat_hash is not None else ""

    def get_chat_by_hash(self, chat_hash: str) -> ChatHistory:
        """Fetch a saved chat (``GET get_chat_by_hash``)."""
        body = self.get(
            endpoints.GET_CHAT_BY_HASH,
            {"chat_hash": _require_text(chat_hash, "chat_hash")},
        )
        return ChatHistory.from_api(body)

    def list_chats(self) -> List[ChatHistory]:
        """All chats of the authenticated user (``GET chats``)."""
        body = self.get(endpoints.CHATS)
        history = body.get("history") if isinstance(body, dict) else []
        return [ChatHistory.from_api(entry) for entry in history or []]

    def delete_chat(
        self,
        chat_ids: Optional[Union[int, Sequence[int]]] = None,
        *,
        chat_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Delete one or more chats of the authenticated user (``POST delete_chat``).

        Chats are addressed by their ``chat_id`` (a single id or a sequence of
        ids).  Their messages and message states are removed with them; the
        answer reports how many rows disappeared (``deleted``) and which ids
        were not found (``not_found``).
        """
        ids = [_as_identifier(cid) for cid in _as_sequence(chat_ids)]
        if chat_id is not None:
            ids.append(_as_identifier(chat_id))
        if not ids:
            raise SSEValueError("chat_ids is required")
        body = self.post(endpoints.DELETE_CHAT, {"chat_ids[]": ids})
        return dict(body or {})

    delete_chats = delete_chat

    # --- internals -----------------------------------------------------------
    @property
    def _can_recover_authentication(self) -> bool:
        return bool(self._refresh_token or (self.username and self.password))

    def _recover_authentication(self) -> None:
        """Refresh an OAuth token, or log in again with a password."""
        if self._refresh_token:
            try:
                self.refresh_access_token()
                return
            except SSEAuthenticationError:
                if not (self.username and self.password):
                    raise
                # A deployment may offer password login as a fallback after
                # an SSO refresh token has been revoked.
        if self.username and self.password:
            self.login()

    def _ensure_authenticated(self) -> None:
        if self.transport.token is None and self.username and self.password:
            with self._auth_lock:
                if self.transport.token is None:
                    self.login()

    def _with_language(self, params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        merged = dict(params or {})
        merged.setdefault("lang", self.language)
        return merged

    def _build_options(
        self,
        options_cls: Any,
        client_defaults: Optional[OptionsLike],
        options: Optional[OptionsLike],
        kwargs: Optional[Dict[str, Any]],
    ) -> Any:
        merged: Dict[str, Any] = {}
        if client_defaults is not None:
            merged.update(
                build_options(options_cls, client_defaults, None).to_dict()
            )
        if options is not None:
            if isinstance(options, dict):
                merged.update(options)
            else:
                merged.update(build_options(options_cls, options, None).to_dict())
        return build_options(options_cls, merged, kwargs or {})

    def _store_oauth_tokens(self, body: Any) -> None:
        payload = body if isinstance(body, dict) else {}
        token = payload.get("token")
        if not token:
            raise SSEAPIError(
                [{"message": "Authentication response does not contain a token"}]
            )
        self._refresh_token = payload.get("refresh_token")
        self.set_token(str(token))


def _collection_scope(
    collection: Optional[CollectionLike] = None,
    *,
    collection_names: Optional[Sequence[str]] = None,
    multi_collection_mode: Optional[str] = None,
    options_dict: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Optional[str]]:
    """The ``(collection_names, multi_collection_mode)`` a request has to carry.

    ``collection`` is one collection or a sequence of them; explicit
    ``collection_names`` win.  The mode comes from the argument, then from the
    options (``multi_collection_mode``), then from the client default; it is
    validated here, because the server refuses an unknown mode with
    ``INVALID_PARAMS`` instead of falling back.  A single collection keeps the
    historical payload shape, i.e. ``{"collection_name": ...}`` rather than a
    one-item list, so old engines stay compatible.
    """
    names: List[str] = []
    if collection_names is not None:
        names = _dedupe_names(collection_names, "collection_names")
    elif collection is not None:
        names = _dedupe_names(
            collection if _is_sequence(collection) else [collection], "collection"
        )

    mode = multi_collection_mode
    if mode is None and options_dict:
        mode = options_dict.get("multi_collection_mode")
    if mode is not None:
        mode = validate_multi_collection_mode(mode)
    return names, mode


def _is_sequence(value: Any) -> bool:
    """Whether ``value`` is a *selection* of collections, not a single one."""
    if isinstance(value, (str, bytes, bytearray, Mapping, Collection)):
        return False
    return isinstance(value, Sequence)


def _dedupe_names(values: Sequence[Any], what: str) -> List[str]:
    """Names of a selection, trimmed and de-duplicated, order preserved."""
    if isinstance(values, (str, bytes, bytearray)) or isinstance(values, Mapping):
        values = [values]
    names: List[str] = []
    for value in values:
        name = _name(value)
        if name and name not in names:
            names.append(name)
    if not names:
        raise SSEValueError(f"{what} has to name at least one collection")
    return names


def _search_options_dict(
    options: OptionsLike, defaults: Optional[OptionsLike]
) -> Dict[str, Any]:
    base = build_options(SearchOptions, defaults, None).to_dict()
    base.update(build_options(SearchOptions, options, None).to_dict())
    return base


def _plain_options(options: Optional[OptionsLike]) -> Dict[str, Any]:
    """Plain dictionary out of any option class or mapping.

    Used where the backend is deliberately permissive (the ``options`` of the
    chat endpoints) and a caller may legitimately mix keys of two option
    classes, so no single class could validate the whole dictionary.
    """
    if options is None:
        return {}
    to_dict = getattr(options, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    if isinstance(options, Mapping):
        return dict(options)
    raise SSEValueError(f"{options!r} is neither an options object nor a dictionary")


def _as_timeout(value: Any) -> float:
    if value is None:
        value = os.environ.get(ENV_API_TIMEOUT) or DEFAULT_TIMEOUT
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SSEConfigError(f"timeout is not a number: {value!r}") from exc


def _first_set(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _require_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise SSEValueError(f"{name} cannot be empty")
    return text


def _name(collection: CollectionLike) -> str:
    if isinstance(collection, Collection):
        return collection.name
    if isinstance(collection, Mapping):
        return _require_text(collection.get("name"), "collection name")
    return _require_text(collection, "collection")


def _as_identifier(value: Any) -> int:
    try:
        identifier = int(value)
    except (TypeError, ValueError) as exc:
        raise SSEValueError(f"identifier has to be a number, got {value!r}") from exc
    if identifier <= 0:
        raise SSEValueError(f"identifier has to be a positive number, got {value!r}")
    return identifier


def _as_sequence(value: Any) -> Iterable[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)):
        return [value]
    if isinstance(value, Sequence):
        return list(value)
    return [value]


def _prepare_files(
    files: Union[FileLike, Sequence[FileLike]],
) -> Tuple[List[Tuple[str, Tuple[str, Any, str]]], List[Any]]:
    """Turn the ``files`` argument into requests' multipart tuples.

    Files opened by the client are returned as second element so the caller can
    close them after the request; file objects passed in are left untouched.
    """
    opened: List[Any] = []
    prepared: List[Tuple[str, Tuple[str, Any, str]]] = []
    try:
        for item in [files] if isinstance(files, tuple) else _as_sequence(files):
            prepared.append((UPLOAD_FILE_FIELD, _unpack_file(item, opened)))
        if not prepared:
            raise SSEValueError("upload_files() needs at least one file")
    except Exception:
        for handle in opened:
            handle.close()
        raise
    return prepared, opened


def _unpack_file(item: FileLike, opened: List[Any]) -> Tuple[str, Any, str]:
    if isinstance(item, (str, os.PathLike)):
        path = os.fspath(item)
        handle = open(path, "rb")
        opened.append(handle)
        name = os.path.basename(path)
        return name, handle, _guess_content_type(name)

    if isinstance(item, tuple):
        if len(item) == 2:
            name, content = item
            content_type = _guess_content_type(str(name))
        elif len(item) == 3:
            name, content, content_type = item
        else:
            raise SSEValueError(
                "A file tuple must be (name, content) or (name, content, type)"
            )
        return str(name), content, str(content_type)

    name = getattr(item, "name", None)
    name = os.path.basename(name) if isinstance(name, str) and name else "document"
    if not hasattr(item, "read"):
        raise SSEValueError(f"{item!r} is not a path, file object or a tuple")
    return name, item, _guess_content_type(name)


def _prepare_metadata_file(
    item: FileLike, opened: List[Any]
) -> Tuple[str, Any, str]:
    """Turn the ``file_metadata_file`` argument into a multipart tuple."""
    if isinstance(item, Mapping):
        raise SSEValueError(
            "Use file_metadata, not file_metadata_file, for a mapping"
        )
    if isinstance(item, (bytes, bytearray)):
        return "metadata.json", bytes(item), "application/json"
    if callable(getattr(item, "read", None)):
        name = getattr(item, "name", None)
        if not isinstance(name, str) or not name:
            return "metadata.json", item, "application/json"

    name, content, content_type = _unpack_file(item, opened)
    if not name.lower().endswith(".json"):
        raise SSEValueError("file_metadata_file must be a .json file")
    if isinstance(content, str):
        content = content.encode("utf-8")
    elif isinstance(content, bytearray):
        content = bytes(content)
    if not isinstance(content, bytes) and not callable(
        getattr(content, "read", None)
    ):
        raise SSEValueError(
            "file_metadata_file content must be JSON text, bytes or a file"
        )
    return name, content, content_type


def _guess_content_type(name: str) -> str:
    return mimetypes.guess_type(name)[0] or "application/octet-stream"
