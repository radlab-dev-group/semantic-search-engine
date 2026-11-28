import os
import json
from sse_api.core.constants import CONFIG_DIR
import logging
import datetime
import re

from typing import Dict, List

from radlab_data.text.utils import TextUtils

from llm_router_lib.client import LLMRouterClient
from llm_router_lib.data_models.builtin_chat import ConversationWithModelRequest
from llm_router_lib.data_models.builtin_utils import GenerativeAnswerModel

from sse_api.system.models import OrganisationUser
from sse_api.chat.models import MessageState
from sse_api.chat.controllers.memory import merge_sources
from sse_api.engine.models import UserQueryResponse, UserQueryResponseAnswer

# Import from engine.core where possible (pure computation functions)
from sse_api.engine.core import (
    convert_search_results_to_doc2answer,
    get_accumulated_docs_by_rank_perc,
)
from sse_api.engine.core.search_engine import (
    convert_search_results_to_enumerated_documents,
)

# Keep DBSemanticSearchController import for backward-compat callers that still need it
from sse_api.engine.controllers.search.semantic import (
    DBSemanticSearchController,
)  # noqa: F401

#: The RAG context of a multi-collection search carries collection-prefixed
#: document names.  The numbered RAG mode is preferred: the answer contains
#: compact clickable references such as ``[1]`` and the collection / document
#: details stay in the source list rendered by the UI.
MULTI_COLLECTION_CITATION_INSTRUCTION = (
    "Kontekst pochodzi z wielu kolekcji. Jeśli dostępne są ponumerowane "
    "fragmenty, cytuj wyłącznie ich numery w nawiasach kwadratowych, np. [1] "
    "lub [1][2]. Nie wypisuj w treści nazw dokumentów ani kolekcji. "
    "Cytuj wyłącznie numery źródeł z kontekstu."
)
MULTI_COLLECTION_ENUMERATED_INSTRUCTION = (
    "Kontekst pochodzi z wielu kolekcji. Po każdym zdaniu opartym na "
    "fragmentach podaj wyłącznie numery wykorzystanych źródeł w nawiasach "
    "kwadratowych, np. [1] lub [1][2]. Nie wypisuj w treści odpowiedzi nazw "
    "dokumentów ani kolekcji; pełne źródła są widoczne w liście cytowań. "
    "Cytuj tylko numery istniejących fragmentów."
)


#: What the answer needs before it can be generated at all.  A chat message
#: often names only the question; the model and the budget of the answer then
#: come from what the deployment has configured, and only then from constants.
DEFAULT_PERCENTAGE_RANK_MASS = 100
DEFAULT_ANSWER_MODEL_ENV = "LLM_ROUTER_GENERATIVE_MODEL"

#: What the reader is told when nothing in the scope supports an answer.  It is
#: a sentence, not a failure: the chat keeps this message as the answer of the
#: turn and stays usable, instead of ending the request with a server error.
NO_CONTEXT_ANSWER = "Brak treści spełniających parametry wyszukiwania"


def _option_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on", "tak"}:
            return True
        if text in {"0", "false", "no", "n", "off", "nie", ""}:
            return False
    return default


def resolve_generation_options(query_options: dict | None) -> dict:
    """Complete the generation options of one answer.

    ``query_options`` reaches the engine from several callers (a search answer, a
    chat message, a client which resends its whole form).  Reading it used to
    mean ``query_options["generative_model"]`` and
    ``query_options["percentage_rank_mass"]`` -- and a chat message which did not
    repeat them crashed or answered nothing.  Here every key the reader needs is
    present: what the caller said wins, the environment fills the model, and a
    constant fills the rest.  Nothing is sent to the model which the caller did
    not ask for, so sampling parameters keep their meaning.
    """
    options = dict(query_options or {})
    model = options.get("generative_model")
    if not isinstance(model, str) or not model.strip():
        model = (
            os.getenv(DEFAULT_ANSWER_MODEL_ENV, "").strip()
            or options.get("query_rewrite_model")
            or ""
        )
    options["generative_model"] = model.strip() if isinstance(model, str) else model

    mass = options.get("percentage_rank_mass")
    try:
        mass = float(mass) if mass is not None and mass != "" else None
    except (TypeError, ValueError):
        mass = None
    if mass is None:
        mass = DEFAULT_PERCENTAGE_RANK_MASS
    options["percentage_rank_mass"] = min(max(int(mass), 0), 100)

    options["system_prompt_with_enumerated_documents"] = _option_bool(
        options.get("system_prompt_with_enumerated_documents"), False
    )
    return options


def _result_items(search_results):
    """Normalise a stored results mapping / list into an iterable of dicts."""
    if isinstance(search_results, dict):
        return list(search_results.values())
    return list(search_results or [])


def is_multi_collection_context(search_results) -> bool:
    """Whether a stored response actually came from more than one collection.

    Single-collection responses are annotated with provenance too, but they
    must keep their traditional answer and citation style.  A prefixed
    ``document_name`` is the strongest signal; several distinct collection ids
    also counts, even for an older response which did not rename documents.
    """
    collections = set()
    prefixed = False
    for item in _result_items(search_results):
        if not isinstance(item, dict):
            continue
        coll = item.get("collection_name") or item.get("collection_display_name")
        if coll:
            collections.add(str(coll))
        original = item.get("original_document_name")
        document = item.get("document_name")
        if original and document and str(document) != str(original):
            prefixed = True
    return len(collections) > 1 or prefixed


def has_collection_provenance(search_results) -> bool:
    """Whether any fragment of a stored response knows its collection."""
    return any(
        isinstance(item, dict)
        and (item.get("collection_name") or item.get("collection_display_name"))
        for item in _result_items(search_results)
    )


#: How a numbered context is cited, whatever the number of collections.  One
#: collection or five, the model is shown ``[1] [2] [3]`` and must answer with
#: the same numbers; the earlier rule only spelled this out for multi-collection
#: answers, so a single-collection chat was left to guess between ``[1]`` and
#: ``[raport.pdf]``.
ENUMERATED_CITATION_INSTRUCTION = (
    "Po każdym zdaniu opartym na fragmentach kontekstu podaj w nawiasach "
    "kwadratowych wyłącznie numery wykorzystanych źródeł, np. [1] lub [1][2]. "
    "Nie wypisuj w treści odpowiedzi nazw dokumentów. Cytuj tylko numery "
    "fragmentów, które istnieją w kontekście."
)


def collection_citation_instruction(
    search_results, system_prompt_with_enumerated_documents: bool
) -> str | None:
    """Citation instruction for a numbered (or legacy) RAG context.

    Returns the instruction the answer needs to cite its sources the way the
    caller can render them, or ``None`` when the prompt already says it.
    """
    if not system_prompt_with_enumerated_documents:
        if not is_multi_collection_context(search_results):
            return None
        return MULTI_COLLECTION_CITATION_INSTRUCTION
    return ENUMERATED_CITATION_INSTRUCTION


class GenerativeModelConfig:
    """
    Konfigurator modeli generatywnych.

    Odczytuje konfigurację z pliku ``generative-models.json`` w następującym
    formacie:

    {
        "api_hosts": {
            "<model_name>": "<host_url>",
            ...
        },
        "active_api_models": [
            "<model_name>",
            ...
        ]
    }

    Po wczytaniu pliku dostępne są:
    * ``active_local_models_hosts`` – mapowanie nazwy modelu → URL hosta.
    """

    # Nazwy kluczy w pliku JSON
    JSON_API_HOSTS = "api_hosts"
    JSON_ACTIVE_API_MODELS = "active_api_models"

    def __init__(self, config_path: str | None = None):
        if config_path is None:
            config_path = os.path.join(CONFIG_DIR, "generative-models.json")
        """
        Inicjalizacja konfiguracji.

        Parameters
        ----------
        config_path : str | None
            Ścieżka do pliku JSON z konfiguracją. ``None`` oznacza,
            że konfiguracja nie zostanie wczytana.
        """
        self._config_path = config_path
        self._models_config_json: dict | None = None

        # Mappings exposed via właściwości
        self._active_local_models_hosts: dict = {}

        if self._config_path is not None:
            self.load()

    # ------------------------------------------------------------------
    # Publiczne właściwości
    # ------------------------------------------------------------------
    @property
    def active_local_models_hosts(self) -> dict:
        """
        Zwraca mapowanie aktywnych modeli → adresów hostów.
        """
        return self._active_local_models_hosts

    # ------------------------------------------------------------------
    # Ładowanie i przetwarzanie pliku konfiguracyjnego
    # ------------------------------------------------------------------
    def load(self, config_path: str | None = None) -> None:
        """
        Wczytuje (lub przeładowuje) konfigurację z pliku JSON.

        Parameters
        ----------
        config_path : str | None
            Opcjonalna alternatywna ścieżka do pliku. Jeśli podana,
            zostanie użyta zamiast ścieżki podanej przy konstrukcji.
        """
        if config_path is not None:
            self._config_path = config_path

        with open(self._config_path, "rt", encoding="utf-8") as f:
            self._models_config_json = json.load(f)

        self._process_config_file()

    def _process_config_file(self) -> None:
        """
        Buduje wewnętrzne słowniki ``_active_local_models_hosts``
        na podstawie wczytanej konfiguracji.
        """
        self._active_local_models_hosts.clear()

        all_api_hosts: dict = self._models_config_json[self.JSON_API_HOSTS]
        active_models: list = self._models_config_json[self.JSON_ACTIVE_API_MODELS]

        for model_name in active_models:
            host_url = all_api_hosts.get(model_name)
            if host_url:
                if "://" not in host_url:
                    host_url = f"http://{host_url}"
                if host_url.endswith("/"):
                    host_url = host_url[:-1]
                self._active_local_models_hosts[model_name] = host_url
            else:
                logging.warning(
                    f"Model '{model_name}' is active but no definition in "
                    f"'{self.JSON_API_HOSTS}'."
                )


class GenerativeModelControllerApi:
    """
    API client for custom local generative models.
    """

    class LocalModelAPI:
        """
        Helper that builds URLs and request templates for a specific local model.
        """

        @staticmethod
        def get_request_data_template(generation_options: dict | None) -> dict:
            """
            Create a baseline request payload for the local API.

            Parameters
            ----------
            generation_options : dict | None
                Optional generation parameters that will overwrite defaults.

            Returns
            -------
            dict
                JSON‑serialisable request body.
            """
            request_data = {
                "question_str": "",
                "question_prompt": "",
                "texts": {},
                "model_name": "",
                "proper_input": True,
                "post_proc_output": False,
                "top_k": 50,
                "top_p": 0.99,
                "temperature": 0.7,
                "typical_p": 1,
                "repetition_penalty": 1.2,
            }
            if generation_options is not None:
                for go, val in generation_options.items():
                    request_data[go] = val

            return request_data

    def __init__(self, deepl_api_key: str):
        """
        Initialise the façade with a DeepL API key.

        Parameters
        ----------
        deepl_api_key : str
            Authentication token for DeepL translation service.
        """
        self.deepl_api_key = deepl_api_key
        self.models_config = GenerativeModelConfig(
            config_path=os.path.join(CONFIG_DIR, "generative-models.json")
        )

    def _create_router_client(self, model_name: str) -> LLMRouterClient:
        api = os.getenv("LLM_ROUTER_API", "").strip()
        if not api:
            api = self.models_config.active_local_models_hosts[model_name]
        if "://" not in api:
            api = f"http://{api}"

        token = os.getenv("LLM_ROUTER_TOKEN", "").strip() or None
        return LLMRouterClient(api=api.rstrip("/"), token=token, timeout=120)

    def generative_answer_local_api_model(
        self,
        question_str: str,
        search_results: dict,
        qa_gen_model: str,
        question_prompt: str = "",
        which_docs: list | None = None,
        use_doc_names_in_response: bool = False,
        generation_options: dict | None = None,
        system_prompt: str or None = None,
        system_prompt_with_enumerated_documents: bool = False,
        response_metadata: dict | None = None,
        rag_context: dict | None = None,
    ) -> (str | None, float | None):
        """
        Request a generative answer from a locally hosted model.

        Parameters
        ----------
        question_str : str
            The user’s question.
        search_results : dict
            Search results to be transformed into context.
        qa_gen_model : str
            Model name as defined in the configuration.
        question_prompt : str
            Optional prompt that will be appended to the question.
        which_docs : list | None
            Sub‑set of documents to include.
        use_doc_names_in_response : bool
            If ``True``, document names are added to the generated answer.
        generation_options : dict | None
            Model‑specific generation parameters.
        system_prompt : str | None
            Optional system prompt that overrides the default.

        Returns
        -------
        tuple
            ``(generated_answer, generation_time)`` where
            ``generated_answer`` is a string or ``None`` on failure,
            and ``generation_time`` is the elapsed time in seconds.
        """

        request_data = self.LocalModelAPI.get_request_data_template(
            generation_options
        )
        request_data["question_str"] = question_str
        request_data["question_prompt"] = question_prompt
        request_data["model_name"] = qa_gen_model
        if rag_context is not None:
            request_data["question_str"] = rag_context["question"]
            request_data["historical_messages"] = rag_context["history"]

        if system_prompt_with_enumerated_documents:
            request_data["system_prompt_with_enumerated_documents"] = True
            request_data["enumerated_documents"] = (
                convert_search_results_to_enumerated_documents(
                    search_results, which_docs
                )
            )
            if rag_context is not None:
                registry = rag_context["registry"]
                request_data["enumerated_documents"] = merge_sources(
                    (
                        []
                        if rag_context["history_only"]
                        else request_data["enumerated_documents"]
                    )
                    + rag_context["sources"],
                    registry,
                )
            if not request_data["enumerated_documents"]:
                return NO_CONTEXT_ANSWER, 0.0
        else:
            request_data["texts"] = convert_search_results_to_doc2answer(
                search_results=search_results,
                which_docs=which_docs,
                use_doc_names_in_response=use_doc_names_in_response,
            )
            if not len(request_data["texts"]):
                return NO_CONTEXT_ANSWER, 0.0

        effective_system_prompt = system_prompt
        instruction = collection_citation_instruction(
            search_results, system_prompt_with_enumerated_documents
        )
        if instruction is not None:
            base = system_prompt.strip() if isinstance(system_prompt, str) else ""
            effective_system_prompt = (
                f"{base}\n\n{instruction}" if base else instruction
            )
        if (
            isinstance(effective_system_prompt, str)
            and effective_system_prompt.strip()
        ):
            request_data["system_prompt"] = effective_system_prompt.strip()

        _r_client = self._create_router_client(qa_gen_model)
        generate = (
            _r_client.generative_answer_with_citations
            if system_prompt_with_enumerated_documents
            else _r_client.generative_answer
        )
        generated_answer = generate(payload=GenerativeAnswerModel(**request_data))

        if system_prompt_with_enumerated_documents:
            allowed = {
                source["n"] for source in request_data["enumerated_documents"]
            }
            referenced = {
                int(number)
                for number in re.findall(r"\[(\d+)\]", generated_answer.response)
            }
            if not referenced.issubset(allowed):
                raise ValueError(
                    "Generated answer contains unknown citation numbers"
                )

        if response_metadata is not None:
            if system_prompt_with_enumerated_documents:
                response_metadata.update(generated_answer.model_dump())
                response_metadata["citations"] = request_data["enumerated_documents"]
                if rag_context is not None:
                    response_metadata["citation_registry"] = rag_context["registry"]
                    response_metadata["answer_source"] = (
                        "history" if rag_context["history_only"] else "rag"
                    )
            elif is_multi_collection_context(search_results):
                # The legacy prompt has no numbered fragments, but the UI
                # still needs a source list with the collection of each cited
                # document.  Derive it from the same chunks that built the
                # context so the badges cannot drift from the answer.
                response_metadata.update(generated_answer.model_dump())
                results_dict = (
                    search_results
                    if isinstance(search_results, dict)
                    else {
                        str(idx): item
                        for idx, item in enumerate(search_results or [])
                    }
                )
                response_metadata["citations"] = (
                    convert_search_results_to_enumerated_documents(
                        results_dict, which_docs
                    )
                )

        generation_time = generated_answer.generation_time
        if generated_answer.response is None:
            logging.error(generated_answer)
            return generated_answer.model_dump(), generation_time

        return generated_answer.response, generation_time

    def rewrite_query(
        self, query: str, history: list[dict], model_name: str, lang: str = "pl"
    ) -> str:
        response = self._create_router_client(model_name).rewrite_query(
            user_last_statement=query,
            historical_messages=history,
            model=model_name,
            lang=lang,
            temperature=0.0,
            max_new_tokens=150,
        )
        return response.rewritten_query

    def conversation_with_local_model(
        self,
        history: List[Dict[str, str]],
        last_user_message: str,
        options: Dict[str, str],
        model_name_path: str,
    ) -> (str | None, float | None):
        """
        Conduct a multi‑turn conversation with a local generative model.

        Parameters
        ----------
        history : List[Dict[str, str]]
            List of prior ``{\"role\": ..., \"content\": ...}`` messages.
        last_user_message : str
            The most recent user utterance.
        options : Dict[str, str]
            Generation options that will be merged into the request payload.
        model_name_path : str
            Name of the model to query.

        Returns
        -------
        tuple
            ``(assistant_message, generation_time)`` where ``assistant_message``
            is the model’s reply (or ``None`` on error) and ``generation_time`` is
            the elapsed time in seconds.
        """
        request_data = self.LocalModelAPI.get_request_data_template(options)

        request_data["user_last_statement"] = last_user_message
        request_data["historical_messages"] = history
        request_data["model_name"] = model_name_path

        _r_client = self._create_router_client(model_name_path)
        chat_assistant_response = _r_client.conversation_with_model(
            payload=ConversationWithModelRequest(**request_data)
        )

        if chat_assistant_response.response is None:
            logging.error(chat_assistant_response)
            return chat_assistant_response.model_dump(), None

        generation_time = chat_assistant_response.generation_time
        assistant_message = chat_assistant_response.response.strip()
        return assistant_message, generation_time


class GenerativeModelController:
    """
    High‑level orchestrator for generative QA workflows.
    """

    available_generation_options = [
        "top_k",
        "top_p",
        "temperature",
        "typical_p",
        "repetition_penalty",
        "max_new_tokens",
    ]

    def __init__(self, store_to_db: bool = True):
        """
        Initialise sub‑controllers and environment variables.

        Parameters
        ----------
        store_to_db : bool
            If ``True`` the generated answers are persisted via Django ORM.
        """
        self.store_to_db = store_to_db
        self.deepl_api_key = os.environ.get("DEEPL_AUTH_KEY", None)

        self.gen_model_controller = GenerativeModelControllerApi(
            deepl_api_key=self.deepl_api_key
        )

    @staticmethod
    def get_user_query_response_answer(
        user_query_response_id: int, organisation_user: OrganisationUser
    ) -> UserQueryResponseAnswer | None:
        """
        Retrieve a stored ``UserQueryResponseAnswer`` by its primary key and verify owner.

        Parameters
        ----------
        user_query_response_id : int
            Database identifier.
        organisation_user : OrganisationUser
            The user whose ownership is verified.

        Returns
        -------
        UserQueryResponseAnswer | None
            The answer instance, or ``None`` if it does not exist or access denied.
        """
        try:
            return UserQueryResponseAnswer.objects.get(
                id=user_query_response_id,
                user_response__user_query__organisation_user=organisation_user,
            )
        except UserQueryResponseAnswer.DoesNotExist:
            return None

    def _prepare_generation_options(self, query_options: dict) -> Dict[str, str]:
        """
        Filter user‑provided options to those supported by the model.

        Parameters
        ----------
        query_options : dict
            Dictionary supplied by the client.

        Returns
        -------
        dict
            Sub‑dictionary containing only recognised generation parameters.
        """
        g_opt = {}
        for opt in self.available_generation_options:
            if opt in query_options:
                g_opt[opt] = query_options[opt]
        return g_opt

    def model_response_cs_rag(
        self,
        query_options: dict,
        last_user_message: str,
        history: List[Dict[str, str]],
        message_state: MessageState | None,
    ) -> (str | None, str | None, str | None):
        """
        Generate a conversational answer using a local model.

        Parameters
        ----------
        query_options : dict
            Options controlling generation, model choice, translation, etc.
        last_user_message : str
            The most recent user utterance.
        history : List[Dict[str, str]]
            Prior dialogue turns.
        message_state : MessageState | None
            Optional state that can modify the incoming user message.

        Returns
        -------
        tuple
            ``(answer, translated_answer, generation_time)`` where any element
            may be ``None`` on failure.
        """
        query_options = resolve_generation_options(query_options)
        generation_options = self._prepare_generation_options(query_options)

        last_user_message = self.handle_message_state(
            last_user_message=last_user_message, message_state=message_state
        )

        ai_message_str, generation_time = (
            self.gen_model_controller.conversation_with_local_model(
                history=history,
                last_user_message=last_user_message,
                options=generation_options,
                model_name_path=query_options["generative_model"],
            )
        )
        if ai_message_str is None:
            logging.error(
                "Problem while generating the assistant message "
                "[model_response_cs_rag!"
            )
            return None, None, None

        ai_message_str_translated = None
        if query_options.get("translate_answer", False):
            if self.deepl_api_key:
                ai_message_str_translated = TextUtils.translate_text_deepl(
                    text_str=ai_message_str,
                    target_lang=query_options["answer_language"],
                    auth_key=self.deepl_api_key,
                )
            else:
                logging.error("DEEPL_AUTH_KEY is not defined!")
        return ai_message_str, ai_message_str_translated, generation_time

    def handle_message_state(
        self, last_user_message: str, message_state: MessageState | None
    ) -> str:
        """
        Apply optional ``MessageState`` transformations to the user message.

        Parameters
        ----------
        last_user_message : str
            Original message.
        message_state : MessageState | None
            Optional state object.

        Returns
        -------
        str
            Possibly modified message.
        """
        if message_state is None:
            return last_user_message
        last_user_message = self._handle_message_state_content_supervisor(
            last_user_message=last_user_message, message_state=message_state
        )
        return last_user_message

    @staticmethod
    def _handle_message_state_content_supervisor(
        last_user_message: str, message_state: MessageState | None
    ) -> str:
        """
        Append ``www_content`` from a ``ContentSupervisorState`` to the message.

        Parameters
        ----------
        last_user_message : str
            Current message text.
        message_state : MessageState | None
            May contain a ``content_supervisor_state`` with ``www_content``.

        Returns
        -------
        str
            Message with any additional content appended.
        """
        if message_state is None:
            return last_user_message
        cs_state = message_state.content_supervisor_state
        if cs_state is None:
            return last_user_message

        if cs_state.www_content and len(cs_state.www_content):
            add_content = ""
            for content_str in cs_state.www_content.values():
                add_content += content_str + "\n"
            last_user_message += f"\n\n{add_content.strip()}"

        return last_user_message

    def generative_answer_for_response(
        self,
        user_response: UserQueryResponse,
        query_instruction: str,
        query_options: dict,
        system_prompt: str or None = None,
        rag_context: dict | None = None,
    ) -> UserQueryResponseAnswer | None:
        """
        Generate a (possibly translated) answer for a stored ``UserQueryResponse``.

        Parameters
        ----------
        user_response : UserQueryResponse
            The persisted user query object.
        query_instruction : str
            Additional instruction that guides the generation.
        query_options : dict
            Dictionary with model choice, generation settings, translation flags, etc.
        system_prompt : str | None
            Optional system prompt for the underlying model.

        Returns
        -------
        UserQueryResponseAnswer | None
            The newly created answer record, or ``None`` on failure.
        """
        # A multi-collection answer must use the numbered RAG mode: the UI
        # turns [1], [2]… into clickable footnotes pointing at the source list.
        # A one-collection response keeps whatever mode the caller requested.
        #: The options as the caller sent them, read through the same tolerant
        #: reader as in the rest of the module (so a missing key never raises).
        query_options = resolve_generation_options(query_options)
        effective_query_options = dict(query_options)
        if is_multi_collection_context(
            getattr(user_response, "detailed_results_json", None)
        ):
            effective_query_options["system_prompt_with_enumerated_documents"] = True

        generation_options = self._prepare_generation_options(
            effective_query_options
        )
        response_metadata = {}

        generated_answer, generation_time = (
            self.generative_answer_for_response_from_api(
                user_response=user_response,
                generative_model=effective_query_options["generative_model"],
                query_instruction=query_instruction,
                percentage_rank_mass=effective_query_options["percentage_rank_mass"],
                use_doc_names_in_response=effective_query_options.get(
                    "use_doc_names_in_response", False
                ),
                generation_options=generation_options,
                system_prompt=system_prompt,
                system_prompt_with_enumerated_documents=effective_query_options.get(
                    "system_prompt_with_enumerated_documents", False
                ),
                response_metadata=response_metadata,
                rag_context=rag_context,
            )
        )

        if generated_answer is None:
            return None

        query_response_answer = UserQueryResponseAnswer(
            user_response=user_response,
            is_generative=True,
            answer_options=effective_query_options,
            query_instruction_prompt=query_instruction,
            generated_answer=generated_answer,
            generative_qa_result_json=response_metadata or None,
            generation_time=datetime.timedelta(seconds=generation_time),
        )

        if self.store_to_db:
            query_response_answer.save()

        if effective_query_options.get("translate_answer", False):
            if self.deepl_api_key:
                target_lang = effective_query_options["answer_language"]
                generated_answer_translated = TextUtils.translate_text_deepl(
                    text_str=generated_answer,
                    target_lang=target_lang,
                    auth_key=self.deepl_api_key,
                )
                query_response_answer.generated_answer_translated = (
                    generated_answer_translated
                )
                if self.store_to_db:
                    query_response_answer.save()
            else:
                logging.error("DEEPL_AUTH_KEY is not defined!")

        return query_response_answer

    def generative_answer_for_response_from_api(
        self,
        user_response: UserQueryResponse,
        generative_model: str,
        query_instruction: str,
        percentage_rank_mass: int,
        use_doc_names_in_response: bool = False,
        generation_options: dict | None = None,
        dont_response_when_no_documents: bool = True,
        system_prompt: str | None = None,
        system_prompt_with_enumerated_documents: bool = False,
        response_metadata: dict | None = None,
        rag_context: dict | None = None,
    ) -> (str | None, float | None):
        """
        Generate an answer using a locally hosted model via HTTP API.

        Parameters
        ----------
        user_response : UserQueryResponse
            The persisted query object.
        generative_model : str
            Name of the local model.
        query_instruction : str
            Prompt that guides generation.
        percentage_rank_mass : int
            Percent of top‑ranked documents to include.
        use_doc_names_in_response : bool
            Whether to prepend document names to each generated fragment.
        generation_options : dict | None
            Model‑specific generation parameters.
        dont_response_when_no_documents : bool
            If ``True`` and no documents are selected, a short explanatory
            string is returned instead of calling the model.
        system_prompt : str | None
            Optional system prompt.

        Returns
        -------
        tuple
            ``(generated_answer, generation_time)`` where ``generated_answer`` is a
            string (or ``None`` on error) and ``generation_time`` is the elapsed
            time in seconds.
        """
        which_docs = get_accumulated_docs_by_rank_perc(
            results={"stats": user_response.general_stats_json},
            perc_rank_gen_qa=percentage_rank_mass,
        )
        logging.info(f"Number of documents to generate response: {len(which_docs)}")
        logging.info(f"generative model to generate answer: {generative_model}")

        if (
            not len(which_docs)
            and dont_response_when_no_documents
            and not (rag_context and rag_context["sources"])
        ):
            return "Brak treści spełniających parametry wyszukiwania", 0.0

        generative_answer_str, generation_time = (
            self.gen_model_controller.generative_answer_local_api_model(
                question_str=user_response.user_query.query_str_prompt,
                search_results=user_response.detailed_results_json,
                qa_gen_model=generative_model,
                question_prompt=query_instruction,
                which_docs=which_docs,
                use_doc_names_in_response=use_doc_names_in_response,
                generation_options=generation_options,
                system_prompt=system_prompt,
                system_prompt_with_enumerated_documents=system_prompt_with_enumerated_documents,
                response_metadata=response_metadata,
                rag_context=rag_context,
            )
        )

        return generative_answer_str, generation_time
