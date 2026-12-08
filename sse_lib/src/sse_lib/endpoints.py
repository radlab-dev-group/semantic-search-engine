"""
endpoints.py
------------

Every REST endpoint exposed by the SSE backend, in one place.

The Django views live in ``sse_api/{data,engine,chat,system}/api.py`` and
their paths are built with ``sse_api.core.constants.prepare_api_url``, i.e.
``<root_url>/<endpoint>`` where ``root_url`` comes from the ``api`` section of
``configs/django-config.json`` (``api`` by default, ``api/v1`` once the
deployment is versioned).  Only the endpoint name is hardcoded here; the prefix
is a client setting.

Paths are deliberately stored **without** a trailing slash because that is how
Django registers them (``path("api/collections", ...)``); a trailing slash is
not redirected and ends with a 404.
"""

from __future__ import annotations

# Prefix prepended to every endpoint when the server config does not say
# otherwise (``main.api.root_url`` in ``django-config.json``).
DEFAULT_API_PREFIX = "api"


# --- authentication -----------------------------------------------------------
LOGIN = "login"
LOGOUT = "logout"
LOGIN_URL = "login_url"
REFRESH_TOKEN = "refresh_token"


# --- collections & indexing (sse_api/data) -------------------------------
NEW_COLLECTION = "new_collection"
UPDATE_COLLECTION = "update_collection"
COLLECTIONS = "collections"
CATEGORIES = "categories"
DOCUMENTS = "documents"
DOCUMENT_CONTENT = "document_content"
UPLOAD_AND_INDEX_FILES = "upload_and_index_files"
INDEXING_STATUS = "indexing_status"
ADD_AND_INDEX_TEXTS = "add_and_index_texts"
QUESTION_TEMPLATES = "question_templates"
FILTER_OPTIONS = "filter_options"


# --- deleting content (sse_api/data) ------------------------------------
DELETE_TEXTS = "delete_texts"
DELETE_DOCUMENTS = "delete_documents"
DELETE_COLLECTION = "delete_collection"
SET_DOCUMENTS_USE_IN_SEARCH = "set_documents_use_in_search"
SET_COLLECTION_OPTIONS = "set_collection_options"
ORGANISATION_USERS = "organisation_users"
SET_COLLECTION_SHARING = "set_collection_sharing"
UPDATE_KNOWLEDGE_QUALITY = "update_knowledge_quality"


# --- search & generation (sse_api/engine) --------------------------------
SEARCH_WITH_OPTIONS = "search_with_options"
SEARCH_HISTORY = "search_history"
GET_SEARCH_HISTORY = "get_search_history"
DELETE_SEARCH_HISTORY = "delete_search_history"
GENERATIVE_ANSWER = "generative_answer"
REWRITE_QUERY = "rewrite_query"
RATE_GENERATIVE_ANSWER = "rate_generative_answer"
GENERATIVE_MODELS = "generative_models"
EMBEDDERS = "embedders"
RERANKERS = "rerankers"


# --- chat (sse_api/chat) -------------------------------------------------
NEW_CHAT = "new_chat"
ADD_USER_MESSAGE = "add_user_message"
SAVE_CHAT = "save_chat"
GET_CHAT_BY_HASH = "get_chat_by_hash"
CHATS = "chats"
DELETE_CHAT = "delete_chat"


# --- service -------------------------------------------------------------
# Public probe used by nginx, load balancers and the Docker HEALTHCHECK.
# It answers without a token and outside the usual response envelope.
HEALTHZ = "healthz"


ALL_ENDPOINTS = frozenset(
    {
        HEALTHZ,
        LOGIN,
        LOGOUT,
        LOGIN_URL,
        REFRESH_TOKEN,
        NEW_COLLECTION,
        UPDATE_COLLECTION,
        COLLECTIONS,
        CATEGORIES,
        DOCUMENTS,
        DOCUMENT_CONTENT,
        UPLOAD_AND_INDEX_FILES,
        ADD_AND_INDEX_TEXTS,
        INDEXING_STATUS,
        QUESTION_TEMPLATES,
        FILTER_OPTIONS,
        DELETE_TEXTS,
        DELETE_DOCUMENTS,
        DELETE_COLLECTION,
        SET_DOCUMENTS_USE_IN_SEARCH,
        SET_COLLECTION_OPTIONS,
        ORGANISATION_USERS,
        SET_COLLECTION_SHARING,
        UPDATE_KNOWLEDGE_QUALITY,
        SEARCH_WITH_OPTIONS,
        SEARCH_HISTORY,
        GET_SEARCH_HISTORY,
        DELETE_SEARCH_HISTORY,
        GENERATIVE_ANSWER,
        REWRITE_QUERY,
        RATE_GENERATIVE_ANSWER,
        GENERATIVE_MODELS,
        EMBEDDERS,
        RERANKERS,
        NEW_CHAT,
        ADD_USER_MESSAGE,
        SAVE_CHAT,
        GET_CHAT_BY_HASH,
        CHATS,
        DELETE_CHAT,
    }
)
