"""
support.py
----------

Test doubles: a ``requests.Session`` replacement which records the outgoing
calls and answers with canned bodies, and a harness which calls a tool through
the real server.  No socket is opened and no API is needed, which is what makes
the endpoint, the payload and the character budget assertable.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional, Sequence

import requests
from sse_lib import SSEClient, Transport
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from sse_mcp.client import SSEConnection
from sse_mcp.config import MCPConfig, load_config
from sse_mcp.server import build_server

HOST = "http://sse.test:8271"

#: The environment every test starts from: a reachable API and credentials.
BASE_ENV = {
    "SSE_API_HOST": HOST,
    "SSE_API_TOKEN": "test-token",
    "SSE_API_TIMEOUT": "30",
}


class Call:
    """One recorded request."""

    def __init__(self, method: str, url: str, kwargs: dict[str, Any]) -> None:
        self.method = method
        self.url = url
        self.params = kwargs.get("params")
        self.json = kwargs.get("json")
        self.headers = kwargs.get("headers") or {}

    @property
    def endpoint(self) -> str:
        """The endpoint name of the call, e.g. ``search_with_options``."""
        return self.url.rsplit("/", 1)[-1]

    @property
    def options(self) -> dict[str, Any]:
        """The parsed ``options`` form field of a search call."""
        return json.loads(self.json["options"]) if self.json else {}

    def __repr__(self) -> str:
        return f"Call({self.method} {self.endpoint})"


class FakeSession:
    """Answers from a route table, from a handler, or from a queue."""

    def __init__(
        self,
        responses: Optional[Sequence[Any]] = None,
        handler: Optional[Callable[[str, str, dict], Any]] = None,
        routes: Optional[dict[str, Any]] = None,
    ) -> None:
        self.responses = list(responses or [])
        self.handler = handler
        self.routes = dict(routes or {})
        self.calls: list[Call] = []
        self.headers: dict[str, str] = {}
        self.verify: Any = True
        self.closed = False

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append(Call(method, url, kwargs))
        if self.handler is not None:
            return self.handler(method, url, kwargs)
        if url.rsplit("/", 1)[-1] in self.routes:
            return self.routes[url.rsplit("/", 1)[-1]]
        if not self.responses:
            raise AssertionError(f"Unexpected request: {method} {url}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self) -> None:
        self.closed = True


# --- canned bodies -----------------------------------------------------------
def response(
    payload: Any = None, status_code: int = 200, text: Optional[str] = None
) -> Any:
    """A real :class:`requests.Response` for :class:`FakeSession`."""
    built = requests.Response()
    built.status_code = status_code
    built.url = HOST
    if payload is not None:
        built._content = json.dumps(payload).encode("utf-8")
        built.headers["Content-Type"] = "application/json"
    else:
        built._content = (text or "").encode("utf-8")
    return built


def ok(body: Any = None) -> Any:
    """Successful envelope: ``{"status": true, "body": ...}``."""
    return response({"status": True, "body": body})


def api_error(errors: Sequence[dict[str, Any]], status_code: int = 200) -> Any:
    """Business error envelope: ``{"status": false, "errors": [...]}``."""
    return response(
        {"status": False, "errors": list(errors)}, status_code=status_code
    )


def login(token: str = "logged-in-token") -> Any:
    """``POST login`` answers outside the envelope."""
    return response({"token": token})


def collections_body(*names: str) -> dict[str, Any]:
    """``GET collections`` with one entry per name."""
    return {
        "collections": [
            {
                "id": index,
                "name": name,
                "display_name": name.title(),
                "description": f"Corpus {name}",
                "document_count": 10 + index,
                "active_document_count": 9 + index,
                "default_generation_options": {"generative_model": "model-a"},
                "can_edit": index == 0,
                "sharing": {"scope": "organisation", "permission": "read"},
            }
            for index, name in enumerate(names)
        ]
    }


def documents_body(*names: str) -> dict[str, Any]:
    """``GET documents``."""
    return {
        "documents": [
            {"id": index, "name": name, "use_in_search": index != 2}
            for index, name in enumerate(names)
        ]
    }


def document_content_body(text: str = "First page. ", **overrides: Any) -> dict:
    """``GET document_content``."""
    body = {
        "document_id": 7,
        "document_name": "doc.pdf",
        "relative_path": "a/doc.pdf",
        "category": "rules",
        "use_in_search": True,
        "content": text,
        "characters": len(text),
        "chunks": 3,
        "from_page": 1,
        "total_pages": 4,
        "next_page": 3,
        "truncated": True,
    }
    body.update(overrides)
    return body


def hit(
    text: str = "A hit of text. ",
    *,
    document_name: str = "doc.pdf",
    score: float = 0.83,
    page_number: int = 12,
    **overrides: Any,
) -> dict[str, Any]:
    """One entry of ``results.detailed_results``."""
    body = {
        "text_str": text,
        "left_context": "before",
        "right_context": "after",
        "score": score,
        "score_normalized": 0.91,
        "similarity": 0.88,
        "document_name": document_name,
        "page_number": page_number,
        "text_number": 3,
        "text_id": 100 + page_number,
        "document_id": 7,
        "char_start": 10,
        "char_end": 90,
    }
    body.update(overrides)
    return body


def search_body(
    *hits: dict[str, Any],
    query_response_id: int = 42,
    query: str = "q",
    collection_names: list[str] | None = None,
    multi_collection_mode: str | None = None,
) -> dict:
    """``POST search_with_options``."""
    body: dict[str, Any] = {
        "query_response_id": query_response_id,
        "results": {
            "query": query,
            "stats": {"total": len(hits)},
            "detailed_results": list(hits),
            "structured_results": [{"duplicated": "on purpose"}],
        },
        "template_prompts": ["prompt"],
    }
    if collection_names is not None:
        body["results"]["collection_names"] = list(collection_names)
    if multi_collection_mode is not None:
        body["results"]["multi_collection_mode"] = multi_collection_mode
    return body


def answer_body(answer: str = "The answer. ", **overrides: Any) -> dict:
    """``POST generative_answer``."""
    body = {
        "response_id": 99,
        "answer": answer,
        "answer_translated": None,
        "generation_time": 1.25,
        "citations": [
            {"document_name": "doc.pdf", "page": 12, "extra": "dropped"},
            "not a mapping",
        ],
    }
    body.update(overrides)
    return body


def history_body(*entries: dict[str, Any]) -> dict[str, Any]:
    """``GET search_history``."""
    return {"history": list(entries)}


def history_entry(
    query_response_id: int = 42,
    query: str = "q",
    collection_name: str = "alpha",
    *,
    with_answer: bool = True,
) -> dict[str, Any]:
    """One entry of the history."""
    entry: dict[str, Any] = {
        "query_id": query_response_id,
        "query_response_id": query_response_id,
        "query": query,
        "created_on": "2026-12-08T10:00:00",
        "collection_name": collection_name,
        "query_options": {"max_results": 8},
        "detailed_results": [hit()],
        "answers": (
            [
                {
                    "response_id": 99,
                    "is_generative": True,
                    "generated_answer": "An answer. ",
                    "rate_value": 4,
                    "rate_comment": "fine",
                    "generation_time": 1.2,
                }
            ]
            if with_answer
            else []
        ),
    }
    return entry


# --- config and connection ---------------------------------------------------
def build_config(**overrides: Any) -> MCPConfig:
    """A validated config, with ``MCPConfig`` fields overridden."""
    env = dict(BASE_ENV)
    env.update(overrides.pop("env", {}))
    # Tests may pass either env={...} or a direct SSE_* keyword for brevity.
    for name in list(overrides):
        if name.startswith("SSE_"):
            env[name] = str(overrides.pop(name))
    config = load_config(env)
    return replace(config, **overrides) if overrides else config


@dataclass
class Harness:
    """A config, its connection and the server which serves it."""

    config: MCPConfig
    connection: SSEConnection
    session: FakeSession
    server: MCPServer

    @property
    def calls(self) -> list[Call]:
        """Every request the session saw."""
        return self.session.calls

    @property
    def last(self) -> Call:
        """The most recent request."""
        return self.session.calls[-1]

    def call(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> CallToolResult:
        """Call a tool through the server, as a client would."""
        return asyncio.run(self.server.call_tool(name, arguments or {}))

    def text(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """The text block of a tool call."""
        return self.call(name, arguments).content[0].text


def build_harness(
    responses: Optional[Sequence[Any]] = None,
    handler: Optional[Callable[[str, str, dict], Any]] = None,
    routes: Optional[dict[str, Any]] = None,
    **config_overrides: Any,
) -> Harness:
    """A harness whose client talks to a :class:`FakeSession`."""
    config = build_config(**config_overrides)
    session = FakeSession(responses=responses, handler=handler, routes=routes)
    transport = Transport(HOST, session=session, retry_backoff=0.0)
    client = SSEClient(
        HOST,
        transport=transport,
        token=config.api_token or None,
        username=config.username or None,
        password=config.password or None,
        language=config.api_language,
        timeout=config.api_timeout,
    )
    connection = SSEConnection(config, client=client)
    return Harness(
        config=config,
        connection=connection,
        session=session,
        server=build_server(config, connection),
    )
