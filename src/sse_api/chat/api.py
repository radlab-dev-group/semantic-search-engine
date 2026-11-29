"""
Top‑level module providing API endpoints for chat operations.

This module defines several Django REST Framework ``APIView`` subclasses that
handle creating chats, adding user messages, retrieving saved chats, and
listing a user's chats.  The views delegate business logic to a ``ChatController``
and rely on custom decorators for request validation, organisation resolution,
and language selection.

All responses are wrapped with ``response_with_status`` to provide a uniform
JSON payload that includes a status flag, optional error information and the
actual response body.
"""

from rest_framework.views import APIView
from django.db import transaction

from sse_api.core.response import response_with_status
from sse_api.core.decorators import required_params_exists, get_default_language
from sse_api.core.errors import error_response
from sse_api.core.errors_list import INVALID_PARAMS
from sse_api.core.validation import (
    request_params,
    required_text,
    optional_text,
    identifier,
    identifiers,
    boolean,
    options_object,
    search_options,
    collection_names,
    multi_collection_mode,
    DEFAULT_MULTI_COLLECTION_MODE,
    MULTI_COLLECTION_MODES,
)
from sse_api.engine.core.multi_collection import (
    dedupe_collection_names,
    merge_chat_search_options,
)

from sse_api.system.core.decorators import get_organisation_user

from sse_api.chat.models import Chat, Message
from sse_api.chat.controllers.chat import ChatController
from sse_api.chat.controllers.deletion import (
    ChatDeletionController,
    ChatDeletionProtected,
)
from sse_api.chat.core.errors import (
    COLLECTION_NOT_FOUND,
    CHAT_ID_NOT_FOUND,
    USER_DENIED_TO_CHAT,
    CANNOT_ADD_MESSAGE_CHAT_RO,
)
from sse_api.engine.core.errors import DELETE_PROTECTED
from sse_api.chat.serializer import (
    ChatSerializer,
    DeepMessageSerializer,
    MessageSerializer,
    MessageStateSerializer,
)

from sse_api.engine.controllers.database.relational_db import RelationalDBController
from sse_api.data.core.constants import MILVUS_CONFIG_PATH


class NewChat(APIView):
    """
    Create a new chat session.

    The endpoint expects optional ``options``, a ``collection_name`` and
    ``search_options`` in the request body.  If a collection name is supplied
    the corresponding collection is fetched from the relational database; a
    missing collection results in an error response.

    The view returns a JSON response containing the serialized newly created
    ``Chat`` object.
    """

    required_params = []
    optional_params = [
        "options",
        "collection_name",
        "collection_names",
        "multi_collection_mode",
        "search_options",
    ]
    input_validators = {
        "options": options_object,
        "collection_name": optional_text,
        "collection_names": collection_names,
        "multi_collection_mode": multi_collection_mode,
        "search_options": search_options,
    }

    chat_controller = ChatController()

    @required_params_exists(
        required_params=required_params, optional_params=optional_params
    )
    @get_organisation_user
    @get_default_language
    def post(self, language, organisation_user, request):
        options_dict = {}
        if "options" in request_params(request):
            options_dict = request_params(request).get("options")

        params = request_params(request)
        collection_name = params.get("collection_name", None)
        raw_names = params.get("collection_names", None)
        target_names = dedupe_collection_names(raw_names)
        if not target_names and collection_name is not None and len(collection_name.strip()):
            target_names = dedupe_collection_names([collection_name])

        collections = []
        for name in target_names:
            coll = RelationalDBController.get_collection(
                collection_name=name, created_by=organisation_user
            )
            if coll is None:
                return response_with_status(
                    status=False,
                    language=language,
                    error_name=COLLECTION_NOT_FOUND,
                    response_body=None,
                )
            collections.append(coll)
        collection = collections[0] if collections else None

        search_options_dict = None
        search_options = params.get("search_options", None)
        if search_options is not None and len(search_options):
            search_options_dict = dict(search_options)
        if target_names:
            search_options_dict = dict(search_options_dict or {})
            search_options_dict["collection_names"] = target_names
            mode = (
                params.get("multi_collection_mode")
                or search_options_dict.get("multi_collection_mode")
                or DEFAULT_MULTI_COLLECTION_MODE
            )
            if mode in MULTI_COLLECTION_MODES:
                search_options_dict["multi_collection_mode"] = mode

        new_chat = self.chat_controller.new_chat(
            organisation_user=organisation_user,
            collection=collection,
            options=options_dict,
            search_options=search_options_dict,
        )

        response_body = {"chat": ChatSerializer(new_chat, many=False).data}
        if target_names:
            response_body["collection_name"] = target_names[0]
            response_body["collection_names"] = target_names
            response_body["multi_collection_mode"] = (search_options_dict or {}).get(
                "multi_collection_mode"
            )
        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body=response_body,
        )


class AddUserMessageToChatWithSystemResponse(APIView):
    """
    Add a user message to an existing chat and generate a system response.

    This view performs several steps:
    1. Validates required and optional parameters.
    2. Retrieves the target ``Chat`` and checks ownership/read‑only status.
    3. Resolves and reauthorizes an explicit or saved collection for RAG.
    4. Persists the user message via ``ChatController.add_user_message``.
    5. Generates an assistant reply using ``ChatController.generate_assistant_message_cs_rag``.
    6. Returns the generated message, timing information, and updated history.
    """

    LAST_QUESTIONS_TO_QUERY = 4
    chat_controller = ChatController(add_to_db=True)

    required_params = ["chat_id", "user_message", "options"]
    optional_params = [
        "collection_name",
        "collection_names",
        "multi_collection_mode",
        "search_options",
        "system_prompt",
    ]
    input_validators = {
        "chat_id": identifier,
        "user_message": required_text,
        "options": options_object,
        "collection_name": optional_text,
        "collection_names": collection_names,
        "multi_collection_mode": multi_collection_mode,
        "search_options": search_options,
        "system_prompt": optional_text,
    }

    @transaction.atomic
    @required_params_exists(
        required_params=required_params, optional_params=optional_params
    )
    @get_organisation_user
    @get_default_language
    def post(self, language, organisation_user, request):
        """Process a user message and return the assistant's reply.

        The request payload must contain:

        - ``chat_id`` (int): Identifier of the target chat.
        - ``user_message`` (str): The message sent by the user.
        - ``options`` (dict): Generation options for the language model.
        - ``collection_name`` (optional, str): Name of the collection used for
          RAG.
        - ``search_options`` (optional, dict): Parameters controlling the
          vector‑store search.
        - ``system_prompt`` (optional, str): Custom system prompt that, if
          provided, overrides the default prompt.

        The method validates ownership, read‑only status and collection
        existence, then delegates to ``ChatController`` for the heavy lifting.
        It finally returns a JSON payload with:

        * ``generation_time`` – time taken by the model,
        * ``history`` – serialized list of all messages in the chat,
        * ``last_state`` – optional serialized ``MessageState``,
        * ``generated_assistant_message`` – the new assistant reply.
        """
        """
        {
            "chat_id": pk,
            "user_message": "user_message",
            "options": genai_options,
            "collection_name": collection["name"],
            "search_options": sse_options
            "system_prompt": system_prompt | None
        }
        """
        chat_id = request_params(request).get("chat_id")
        user_message = request.data.get("user_message")
        options_dict = request_params(request).get("options")

        system_prompt = request.data.get("system_prompt", None)
        if system_prompt is not None and len(system_prompt.strip()):
            system_prompt = system_prompt.strip()
        else:
            system_prompt = None

        params = request_params(request)
        search_options_dict = {}
        if "search_options" in params:
            search_options_dict = dict(params.get("search_options") or {})
        collection_name = params.get("collection_name", None)
        raw_names = params.get("collection_names", None)

        """
        search options dict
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
          "return_with_factored_fields": false,
          "relative_path_contains": [
            "https://cam.waw.pl"
          ]
        }
        """

        chat_obj = self.chat_controller.get_chat_by_id(chat_id=chat_id)
        if chat_obj is None:
            return response_with_status(
                status=False,
                language=language,
                error_name=CHAT_ID_NOT_FOUND,
                response_body=None,
            )
        chat_obj = type(chat_obj).objects.select_for_update().get(pk=chat_obj.pk)
        if chat_obj.organisation_user != organisation_user:
            return response_with_status(
                status=False,
                language=language,
                error_name=USER_DENIED_TO_CHAT,
                response_body=None,
            )

        if chat_obj.read_only:
            return response_with_status(
                status=False,
                language=language,
                error_name=CANNOT_ADD_MESSAGE_CHAT_RO,
                response_body=None,
            )

        chat_saved_options = (
            chat_obj.search_options
            if isinstance(chat_obj.search_options, dict)
            else {}
        )
        explicit = raw_names is not None or collection_name is not None
        target_names = dedupe_collection_names(raw_names)
        if not target_names and raw_names is None and collection_name is not None:
            if collection_name.strip():
                target_names = dedupe_collection_names([collection_name])
        if not target_names and not explicit:
            target_names = dedupe_collection_names(
                chat_saved_options.get("collection_names")
            )
            if not target_names and chat_obj.collection_id is not None:
                target_names = [chat_obj.collection.name]
        if not target_names:
            # No explicit scope, nothing saved on the chat and no primary
            # collection: RAG chat has nowhere to search.
            return response_with_status(
                status=False,
                language=language,
                error_name=COLLECTION_NOT_FOUND,
                response_body=None,
            )

        collections = []
        for name in target_names:
            coll = RelationalDBController.get_collection(
                collection_name=name, created_by=organisation_user
            )
            if coll is None:
                return response_with_status(
                    status=False,
                    language=language,
                    error_name=COLLECTION_NOT_FOUND,
                    response_body=None,
                )
            collections.append(coll)
        collection = collections[0] if collections else None

        # The chat's saved generation options are inherited the same way:
        # a message which sends only ``chat_id``/``user_message``/``options``
        # keeps the model and the RAG switches the chat was opened with.
        chat_saved_generation = (
            chat_obj.options if isinstance(chat_obj.options, dict) else {}
        )
        merged_generation = {
            key: value
            for key, value in chat_saved_generation.items()
            if value is not None
        }
        merged_generation.update(
            {
                key: value
                for key, value in (options_dict or {}).items()
                if value is not None
            }
        )
        options_dict = merged_generation
        # The system prompt of the chat (with its citation instruction) is
        # inherited when a follow-up does not send one, and a prompt sent
        # with a message becomes the chat's prompt for the next ones.
        if system_prompt is None:
            saved_prompt = chat_saved_generation.get("system_prompt")
            if isinstance(saved_prompt, str) and saved_prompt.strip():
                system_prompt = saved_prompt.strip()
        if system_prompt:
            options_dict["system_prompt"] = system_prompt

        # The chat's saved search settings are inherited by every message:
        # whatever the message does not send comes from the chat, whatever
        # it sends wins per key (including per-collection categories).
        # The merged settings are written back to the chat, so a change
        # made in one message (e.g. a moved slider) is the starting point
        # of the next one instead of being lost.
        search_options_dict = merge_chat_search_options(
            chat_saved_options, search_options_dict
        )
        if target_names:
            search_options_dict["collection_names"] = target_names
            mode = (
                params.get("multi_collection_mode")
                or search_options_dict.get("multi_collection_mode")
                or chat_saved_options.get("multi_collection_mode")
                or DEFAULT_MULTI_COLLECTION_MODE
            )
            if mode in MULTI_COLLECTION_MODES:
                search_options_dict["multi_collection_mode"] = mode
        # Persist the merged tuning/scope settings on the chat, but keep
        # an explicitly chosen collection per-request only: it must not
        # replace the chat's saved collection for the next message.
        persisted_options = dict(search_options_dict)
        if explicit:
            if "collection_names" in chat_saved_options:
                persisted_options["collection_names"] = chat_saved_options[
                    "collection_names"
                ]
            else:
                persisted_options.pop("collection_names", None)
            if "multi_collection_mode" in chat_saved_options:
                persisted_options["multi_collection_mode"] = chat_saved_options[
                    "multi_collection_mode"
                ]
            else:
                persisted_options.pop("multi_collection_mode", None)
        chat_obj.search_options = persisted_options
        chat_obj.options = dict(options_dict)
        chat_obj.save(update_fields=["search_options", "options"])
        collection_name = target_names[0] if target_names else None

        history, last_user_message = self.chat_controller.add_user_message(
            chat=chat_obj,
            message=user_message,
            options=options_dict,
            search_options=search_options_dict,
        )

        assistant_msg, history, message_state, generation_time = (
            self.chat_controller.generate_assistant_message_cs_rag(
                chat=chat_obj,
                collection=collection,
                collections=collections,
                last_user_message=last_user_message,
                history=history,
                options=options_dict,
                organisation_user=organisation_user,
                sse_engin_config_path=MILVUS_CONFIG_PATH,
                last_questions_to_query=self.LAST_QUESTIONS_TO_QUERY,
                system_prompt=system_prompt,
            )
        )

        response_body = {
            "generation_time": generation_time,
            "history": MessageSerializer(history, many=True).data,
            "last_state": (
                MessageStateSerializer([message_state], many=True).data
                if message_state is not None
                else None
            ),
            "generated_assistant_message": assistant_msg,
        }
        if message_state is not None and message_state.rag_message_state is not None:
            rag_state = message_state.rag_message_state
            response_body["answer_source"] = (
                (rag_state.sse_answer.generative_qa_result_json or {}).get(
                    "answer_source", "rag"
                )
                if rag_state.sse_answer is not None
                else "llm_fallback"
            )
            response_body["rewritten_query"] = rag_state.extracted_query
            response_body["citations"] = (
                (rag_state.sse_answer.generative_qa_result_json or {}).get(
                    "citations", []
                )
                if rag_state.sse_answer is not None
                else []
            )

        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body=response_body,
        )


class SetChatStateAsSaved(APIView):
    """
    Mark a chat as saved (read‑only) or make it editable again.

    The endpoint expects ``chat_id`` and a boolean ``read_only`` flag.  It
    validates that the requesting user owns the chat and then updates the
    ``read_only`` attribute via ``ChatController.set_chat_as_saved``.  The
    response contains the new ``chat_hash`` that can be used to retrieve the
    saved chat later.
    """

    required_params = ["chat_id", "read_only"]
    input_validators = {"chat_id": identifier, "read_only": boolean}

    chat_controller = ChatController(add_to_db=True)

    @required_params_exists(required_params=required_params)
    @get_organisation_user
    @get_default_language
    def post(self, language, organisation_user, request):
        chat_id = request_params(request).get("chat_id")
        read_only = request_params(request).get("read_only")
        chat_obj = self.chat_controller.get_chat_by_id(chat_id=chat_id)
        if chat_obj is None:
            return response_with_status(
                status=False,
                language=language,
                error_name=CHAT_ID_NOT_FOUND,
                response_body=None,
            )
        if chat_obj.organisation_user != organisation_user:
            return response_with_status(
                status=False,
                language=language,
                error_name=USER_DENIED_TO_CHAT,
                response_body=None,
            )

        chat_hash = self.chat_controller.set_chat_as_saved(
            chat=chat_obj, read_only=read_only
        )

        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body={"chat_hash": chat_hash},
        )


class GetSavedChatByHash(APIView):
    """
    Retrieve a previously saved (read‑only) chat using its hash.

    The view only returns chats that have been marked as saved.  If the chat
    does not exist, an empty history is returned.  Ownership is verified to
    prevent leaking another organisation's data.
    """

    required_params = ["chat_hash"]
    input_validators = {"chat_hash": required_text}

    chat_controller = ChatController(add_to_db=True)

    @required_params_exists(required_params=required_params)
    @get_organisation_user
    @get_default_language
    def get(self, language, organisation_user, request):
        chat_hash = request_params(request).get("chat_hash")

        chat_obj = self.chat_controller.get_chat_by_chat_hash(
            chat_hash=chat_hash, only_saved=True
        )
        if chat_obj is None:
            chat_messages = []
        else:
            if chat_obj.organisation_user != organisation_user:
                return response_with_status(
                    status=False,
                    language=language,
                    error_name=USER_DENIED_TO_CHAT,
                    response_body=None,
                )
            chat_messages = self.chat_controller.get_chat_messages(chat=chat_obj)

        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body=self.prepare_response_body(
                chat=chat_obj, chat_messages=chat_messages
            ),
        )

    @staticmethod
    def prepare_response_body(chat: Chat, chat_messages: list[Message]):
        """
        Create a consistent response dictionary for a chat.

        Parameters
        ----------
        chat : Chat | None
            The ``Chat`` instance, or ``None`` if not found.
        chat_messages : list[Message]
            List of ``Message`` objects belonging to the chat.

        Returns
        -------
        dict
            Mapping with keys:

            * ``chat_id`` – primary key of the chat or ``None``,
            * ``is_read_only`` – ``chat.read_only`` flag or ``None``,
            * ``chat_history`` – serialized list of messages.
        """
        chat_options = (
            chat.search_options
            if chat is not None and isinstance(chat.search_options, dict)
            else {}
        )
        saved_names = chat_options.get("collection_names")
        if not isinstance(saved_names, list):
            saved_names = []
        if not saved_names and chat is not None and chat.collection_id is not None:
            saved_names = [chat.collection.name]
        row = {
            "chat_id": chat.pk if chat is not None else None,
            "is_read_only": chat.read_only if chat else None,
            "collection_name": (
                chat.collection.name
                if chat is not None and chat.collection_id is not None
                else (saved_names[0] if saved_names else None)
            ),
            "chat_history": DeepMessageSerializer(chat_messages, many=True).data,
        }
        if saved_names:
            row["collection_names"] = saved_names
            mode = chat_options.get("multi_collection_mode")
            if mode:
                row["multi_collection_mode"] = mode
        return row


class ListOfUserChats(APIView):
    """
    Return a list of all chats belonging to the authenticated user.

    Each entry in the returned ``history`` list mirrors the structure produced
    by :meth:`GetSavedChatByHash.prepare_response_body`, i.e. it contains the
    chat identifier, its read‑only status and the full message history.
    """

    chat_controller = ChatController(add_to_db=True)

    @get_organisation_user
    @get_default_language
    def get(self, language, organisation_user, request):
        chat_objs = self.chat_controller.get_list_of_user_chats(
            user=organisation_user,
        )

        history = []
        for chat_obj in chat_objs:
            chat_messages = self.chat_controller.get_chat_messages(chat=chat_obj)
            single_chat_body = GetSavedChatByHash.prepare_response_body(
                chat=chat_obj, chat_messages=chat_messages
            )
            history.append(single_chat_body)

        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body={"history": history},
        )


class DeleteChat(APIView):
    """
    Delete one or more chats belonging to the authenticated user.

    Chats can be given by ``chat_ids[]`` and/or by ``chat_id`` (at least one
    of them is required).  The messages of the chats and their message states
    are removed with them; the underlying search queries and answers keep
    their life.
    """

    required_params = []
    optional_params = [
        "chat_ids[]",
        "chat_id",
    ]
    input_validators = {
        "chat_ids[]": identifiers,
        "chat_id": identifier,
    }

    @required_params_exists(
        required_params=required_params, optional_params=optional_params
    )
    @get_organisation_user
    @get_default_language
    def post(self, language, organisation_user, request, *args, **kwargs):
        params = request_params(request)
        chat_ids = list(params.get("chat_ids[]") or [])
        if params.get("chat_id") is not None:
            chat_ids.append(params["chat_id"])

        if not chat_ids:
            return error_response(INVALID_PARAMS, language)

        controller = ChatDeletionController()
        try:
            result = controller.delete_chats(
                organisation_user=organisation_user,
                chat_ids=chat_ids,
            )
        except ChatDeletionProtected:
            return response_with_status(
                status=False, language=language, error_name=DELETE_PROTECTED
            )

        if not result.deleted.get("chats"):
            return response_with_status(
                status=False,
                language=language,
                error_name=CHAT_ID_NOT_FOUND,
            )

        return response_with_status(
            status=True,
            language=language,
            error_name=None,
            response_body=result.as_dict(),
        )

    delete = post
