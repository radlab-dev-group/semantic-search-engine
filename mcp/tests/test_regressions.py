"""
test_regressions.py
-------------------

End-to-end regressions for the 0.1.10 MCP review.  These exercise the server
and the real ``sse_lib`` request shapes, not just isolated helper functions.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import venv
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError
from sse_lib import DocumentPreview, SSEClient, Transport

from sse_mcp.auth import PassThroughTokenVerifier, StaticTokenVerifier, auth_settings
from sse_mcp.budget import compact_json, fit_payload
from sse_mcp.client import ConnectionProvider, SSEConnection
from sse_mcp.config import MCPConfigError, load_config
from sse_mcp.document_cursor import DocumentCursor
from sse_mcp.projection import project_document_preview
from sse_mcp.server import _check, main

from support import (  # noqa: E402 - tests directory is on sys.path
    HOST,
    FakeSession,
    answer_body,
    api_error,
    build_harness,
    collections_body,
    document_content_body,
    hit,
    history_body,
    history_entry,
    ok,
    search_body,
)


ALLOW_ALPHA = {"SSE_MCP_ALLOW_COLLECTIONS": "alpha"}


# --- allowlist enforcement on every indirect read ----------------------------
def test_mixed_allowed_and_denied_multi_search_is_rejected_before_io() -> None:
    harness = build_harness(env=ALLOW_ALPHA)
    with pytest.raises(ToolError) as caught:
        harness.call("search", {"query": "q", "collections": ["alpha", "secret"]})
    assert "secret" in str(caught.value)
    assert "Every requested collection" in str(caught.value)
    assert harness.calls == []


def test_whoami_does_not_reveal_names_outside_the_allowlist() -> None:
    harness = build_harness(
        routes={
            "collections": ok(collections_body("alpha", "secret")),
            "organisation_users": ok({"users": []}),
            "healthz": ok({"healthy": True}),
        },
        env=ALLOW_ALPHA,
    )
    result = harness.call("whoami")
    assert result.structured_content["visible_collections"] == ["alpha"]
    assert "secret" not in result.content[0].text


def test_history_filters_single_and_legacy_multi_searches_before_limit() -> None:
    secret = history_entry(1, "secret query", collection_name="secret")
    mixed = history_entry(2, "mixed query")
    mixed["collection_names"] = ["alpha", "secret"]
    legacy = history_entry(3, "legacy query")
    legacy["query_options"]["collection_names"] = ["alpha", "secret"]
    allowed_4 = history_entry(4, "first allowed")
    allowed_5 = history_entry(5, "second allowed")
    harness = build_harness(
        routes={
            "search_history": ok(
                history_body(secret, mixed, legacy, allowed_4, allowed_5)
            )
        },
        env=ALLOW_ALPHA,
    )
    first = harness.call("list_search_history", {"limit": 1}).structured_content
    assert first["reported"] == 2
    assert [entry["query_response_id"] for entry in first["history"]] == [4]
    assert first["next_offset"] == 1
    second = harness.call(
        "list_search_history", {"limit": 1, "offset": first["next_offset"]}
    ).structured_content
    assert [entry["query_response_id"] for entry in second["history"]] == [5]
    assert second["next_offset"] is None


def test_get_search_denies_an_out_of_scope_identifier() -> None:
    harness = build_harness(
        routes={
            "get_search_history": ok(
                history_entry(42, "private", collection_name="secret")
            )
        },
        env=ALLOW_ALPHA,
    )
    with pytest.raises(ToolError) as caught:
        harness.call("get_search", {"query_response_id": 42})
    assert "No allowed stored search" in str(caught.value)
    assert "private" not in str(caught.value)


def test_generate_answer_checks_every_collection_before_calling_the_llm() -> None:
    entry = history_entry(42, "private")
    entry["collection_names"] = ["alpha", "secret"]
    harness = build_harness(
        routes={
            "get_search_history": ok(entry),
            "generative_answer": ok(answer_body()),
        },
        env=ALLOW_ALPHA,
    )
    with pytest.raises(ToolError):
        harness.call(
            "generate_answer",
            {"query_response_id": 42, "generative_model": "model-a"},
        )
    assert [call.endpoint for call in harness.calls] == ["get_search_history"]


def test_templates_and_filter_options_cannot_leak_other_collections() -> None:
    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "filter_options":
            return ok(
                {
                    "templates": {"alpha": [], "secret": [{"query": "hidden"}]},
                    "categories": ["public", "hidden-category"],
                    "urls": [],
                    "chunking_defaults": {"max_tokens_in_chunk": 500},
                    "future_organisation_wide_field": "hidden",
                }
            )
        if endpoint == "collections":
            return ok(collections_body("alpha", "secret"))
        if endpoint == "categories":
            assert kwargs["params"]["collection_name"] == "alpha"
            return ok({"categories": ["public"]})
        if endpoint == "question_templates":
            return ok({"templates": {"alpha": [], "secret": [{"query": "hidden"}]}})
        raise AssertionError(url)

    harness = build_harness(handler=handler, env=ALLOW_ALPHA)
    payload = harness.call("list_filter_options").structured_content
    assert payload["categories"] == ["public"]
    assert payload["templates"] == {"alpha": []}
    assert payload["filtered_by_allowlist"] is True
    assert "future_organisation_wide_field" not in payload

    templates = harness.call("list_question_templates").structured_content
    assert templates == {"alpha": []}


# --- document windows and cursors --------------------------------------------
def test_document_cursor_reconstructs_every_character_and_drops_text_id() -> None:
    page_two = "A" * 2400
    page_three = "Third page."

    def preview(page: int) -> dict[str, Any]:
        content = page_two if page == 2 else page_three
        return document_content_body(
            content,
            from_page=page,
            total_pages=3,
            next_page=3 if page == 2 else None,
            truncated=page == 2,
            chunk_type="clear_texts",
            pages=[{"page": page, "content": content, "chunks": 1}],
        )

    def handler(method: str, url: str, kwargs: dict[str, Any]) -> Any:
        params = kwargs["params"]
        if "text_id" in params:
            # The backend pins a text_id read to the hit's page and one page,
            # even when the caller asked for page 1 and a wider window.
            return ok(preview(2))
        assert "text_id" not in params
        assert params["document_id"] == 7
        assert params["chunk_type"] == "clear_texts"
        return ok(preview(params["from_page"]))

    harness = build_harness(handler=handler, SSE_MCP_MAX_DOCUMENT_CHARS="1000")
    result = harness.call(
        "get_document_content",
        {
            "collection": "alpha",
            "text_id": 112,
            "from_page": 1,
            "max_pages": 10,
            "chunk_type": "clear_texts",
        },
    )
    parts: list[str] = []
    starts: list[int] = []
    while True:
        payload = result.structured_content
        parts.append(payload["text"])
        starts.append(payload["char_start"])
        cursor = payload["next_cursor"]
        if not cursor:
            break
        result = harness.call("get_document_content", {"cursor": cursor})

    assert "".join(parts) == page_two + page_three
    assert starts == [0, 1000, 2000, 0]
    assert [call.params.get("from_page") for call in harness.calls] == [1, 2, 2, 3]
    assert all(call.params.get("max_pages") == 1 for call in harness.calls[1:])


@pytest.mark.parametrize("budget", [1000, 700, 500])
def test_document_windows_stay_lossless_when_the_total_budget_is_tight(
    budget: int,
) -> None:
    raw = "Zażółć gęślą jaźń — exact budgeted window. \n" * 90
    harness = build_harness(
        routes={
            "document_content": ok(
                document_content_body(raw, next_page=None, truncated=False)
            )
        },
        SSE_MCP_TOTAL_CHAR_BUDGET=str(budget),
    )
    result = harness.call(
        "get_document_content", {"collection": "alpha", "document": "doc.pdf"}
    )
    parts: list[str] = []
    for _ in range(500):
        payload = result.structured_content
        assert len(compact_json(payload)) <= budget
        assert len(result.content[0].text) <= budget
        parts.append(payload["text"])
        if not payload.get("next_cursor"):
            assert payload["truncated"] is False
            break
        result = harness.call(
            "get_document_content", {"cursor": payload["next_cursor"]}
        )
    else:  # pragma: no cover - guards a cursor which fails to advance
        pytest.fail("document continuation did not terminate")
    assert "".join(parts) == raw


def test_document_budget_too_small_for_a_cursor_fails_without_losing_text() -> None:
    harness = build_harness(
        routes={"document_content": ok(document_content_body("x" * 5000))},
        SSE_MCP_TOTAL_CHAR_BUDGET="100",
    )
    with pytest.raises(ToolError, match="too small for a lossless document"):
        harness.call(
            "get_document_content",
            {"collection": "alpha", "document": "doc.pdf"},
        )


def test_highlight_offsets_are_relative_to_the_returned_excerpt() -> None:
    raw = "x" * 2000
    preview = DocumentPreview.from_api(
        document_content_body(
            raw,
            total_pages=1,
            next_page=None,
            highlight={"char_start": 1500, "char_end": 1520, "page": 1},
        )
    )
    cfg = load_config(
        {
            "SSE_API_HOST": HOST,
            "SSE_API_TOKEN": "t",
            "SSE_MCP_MAX_DOCUMENT_CHARS": "500",
        }
    )
    result = project_document_preview(
        preview, cfg, collection="alpha", prefer_highlight=True
    )
    highlight = result.payload["highlight"]
    assert result.payload["highlight_in_excerpt"] is True
    assert (
        result.payload["text"][highlight["char_start"] : highlight["char_end"]]
        == raw[1500:1520]
    )


def test_cursor_is_validated_and_rechecks_the_allowlist() -> None:
    forged = DocumentCursor(
        collection="secret",
        document_id=7,
        document_name="doc.pdf",
        chunk_type="clear_texts",
        from_page=2,
        max_pages=1,
    ).encode()
    allowed = DocumentCursor(
        collection="alpha",
        document_id=7,
        document_name="doc.pdf",
        chunk_type="clear_texts",
        from_page=1,
        max_pages=1,
    ).encode()
    noncanonical = allowed[:4] + "!!!!" + allowed[4:]
    spaced_name = DocumentCursor(
        collection="alpha",
        document_id=None,
        document_name=" doc.pdf ",
        chunk_type="clear_texts",
        from_page=1,
        max_pages=1,
    )
    assert DocumentCursor.decode(spaced_name.encode()) == spaced_name
    harness = build_harness(env=ALLOW_ALPHA)
    for arguments in (
        {"cursor": "not-a-cursor"},
        {"cursor": forged},
        {"cursor": noncanonical},
    ):
        with pytest.raises(ToolError):
            harness.call("get_document_content", arguments)
    assert harness.calls == []


def test_cursor_past_the_end_is_a_readable_tool_error() -> None:
    forged = DocumentCursor(
        collection="alpha",
        document_id=7,
        document_name="doc.pdf",
        chunk_type="clear_texts",
        from_page=1,
        max_pages=1,
        offset=5000,
    ).encode()
    harness = build_harness(
        routes={
            "document_content": ok(
                document_content_body("short", next_page=None, truncated=False)
            )
        }
    )
    with pytest.raises(ToolError, match="past the end"):
        harness.call("get_document_content", {"cursor": forged})


# --- hard budgets and technical hit identity ---------------------------------
@pytest.mark.parametrize("budget", [100, 400, 1000])
def test_both_search_representations_obey_the_total_budget(budget: int) -> None:
    harness = build_harness(
        routes={
            "search_with_options": ok(
                search_body(hit(text="z" * 50000, collection_name="alpha"))
            )
        },
        SSE_MCP_TOTAL_CHAR_BUDGET=str(budget),
    )
    result = harness.call("search", {"query": "q", "collection": "alpha"})
    assert len(compact_json(result.structured_content)) <= budget
    assert len(result.content[0].text) <= budget
    assert result.structured_content["query_response_id"] == 42
    for entry in result.structured_content.get("hits") or []:
        assert entry["collection_name"] == "alpha"
        assert len(entry["text"]) < 50000


def test_minimal_budget_reserves_exact_room_for_its_truncation_flag() -> None:
    fitted, changed = fit_payload(
        {
            "query_response_id": 42,
            "response_id": 99,
            "collection": "a",
            "collection_name": "a",
            "document_id": 7,
            "text_id": 8,
            "next_cursor": "x" * 300,
            "truncated": True,
        },
        100,
    )
    assert changed is True
    assert len(compact_json(fitted)) <= 100
    assert fitted["query_response_id"] == 42
    assert fitted["response_id"] == 99
    assert fitted["budget_truncated"] is True


def test_large_mapping_is_valid_bounded_json_in_both_representations() -> None:
    harness = build_harness(
        routes={
            "filter_options": ok(
                {"categories": [f"category-{index}" for index in range(1000)]}
            )
        },
        SSE_MCP_TOTAL_CHAR_BUDGET="500",
    )
    result = harness.call("list_filter_options")
    assert len(compact_json(result.structured_content)) <= 500
    assert len(result.content[0].text) <= 500
    assert result.structured_content["budget_truncated"] is True
    # The text block is JSON after its heading, never a cut mid-token string.
    json.loads(result.content[0].text.split("\n", 1)[1])


def test_history_and_hit_pages_are_bounded_and_pageable() -> None:
    entry = history_entry(42)
    entry["detailed_results"] = [
        hit(text=str(index) * 100, page_number=index + 1) for index in range(8)
    ]
    harness = build_harness(
        routes={
            "get_search_history": ok(entry),
            "search_history": ok(history_body(entry)),
        },
        SSE_MCP_TOTAL_CHAR_BUDGET="700",
    )
    detail = harness.call(
        "get_search", {"query_response_id": 42, "hit_offset": 2, "hit_limit": 2}
    )
    assert detail.structured_content["hit_offset"] == 2
    returned = detail.structured_content["returned_hits"]
    assert 1 <= returned <= 2
    assert detail.structured_content["next_hit_offset"] == 2 + returned
    assert len(compact_json(detail.structured_content)) <= 700
    listed = harness.call("list_search_history")
    assert len(compact_json(listed.structured_content)) <= 700
    assert len(listed.content[0].text) <= 700


# --- conversational rewrite ---------------------------------------------------
def test_rewrite_forwards_bounded_chronological_turns() -> None:
    turns = [
        {"user": "Tell me about Acme.", "assistant": "Acme is a company."},
        {"user": "Where is it based?", "assistant": "It is based in Warsaw."},
    ]
    harness = build_harness(
        routes={"rewrite_query": ok({"rewritten_query": "Acme salary"})},
        env={"SSE_MCP_DEFAULT_GENERATIVE_MODEL": "model-a"},
    )
    harness.call(
        "rewrite_query",
        {"query": "and its salary?", "historical_messages": turns},
    )
    assert harness.last.json["historical_messages"] == turns


def test_rewrite_rejects_unbounded_or_malformed_history_before_io() -> None:
    harness = build_harness(env={"SSE_MCP_DEFAULT_GENERATIVE_MODEL": "model-a"})
    tools = asyncio.run(harness.server.list_tools())
    rewrite = next(tool for tool in tools if tool.name == "rewrite_query")
    turn_schema = rewrite.input_schema["$defs"]["ConversationTurn"]
    assert turn_schema["additionalProperties"] is False
    assert set(turn_schema["required"]) == {"user", "assistant"}
    turns = [{"user": "u", "assistant": "a"}] * 13
    for history in (turns, [{"user": "u", "assistant": "a", "extra": "x"}]):
        with pytest.raises(ToolError):
            harness.call(
                "rewrite_query",
                {"query": "q", "historical_messages": history},
            )
    assert harness.calls == []


# --- HTTP authentication and identity isolation -------------------------------
def http_env(**overrides: str) -> dict[str, str]:
    env = {
        "SSE_API_HOST": HOST,
        "SSE_API_TOKEN": "upstream-token",
        "SSE_MCP_TRANSPORT": "http",
        "SSE_MCP_HTTP_HOST": "0.0.0.0",
    }
    env.update(overrides)
    return env


def test_non_loopback_http_fails_closed_without_client_authentication() -> None:
    with pytest.raises(MCPConfigError, match="unauthenticated"):
        load_config(http_env())
    with pytest.raises(MCPConfigError, match="at least 32"):
        load_config(http_env(SSE_MCP_AUTH_TOKEN="short"))
    with pytest.raises(MCPConfigError, match="SSE_MCP_PUBLIC_URL"):
        load_config(http_env(SSE_MCP_AUTH_TOKEN="x" * 32))
    with pytest.raises(MCPConfigError, match="must use https"):
        load_config(
            http_env(
                SSE_MCP_AUTH_TOKEN="x" * 32,
                SSE_MCP_PUBLIC_URL="http://mcp.example.test/mcp",
            )
        )


def test_shared_http_disables_stored_search_tools_unless_explicitly_opted_in() -> (
    None
):
    shared = build_harness(
        env={
            "SSE_MCP_TRANSPORT": "http",
            "SSE_MCP_AUTH_TOKEN": "x" * 32,
        }
    )
    names = {tool.name for tool in asyncio.run(shared.server.list_tools())}
    assert not names & {"list_search_history", "get_search", "generate_answer"}
    opted_in = load_config(
        http_env(
            SSE_MCP_AUTH_TOKEN="x" * 32,
            SSE_MCP_PUBLIC_URL="https://mcp.example.test/mcp",
            SSE_MCP_ALLOW_SHARED_HISTORY="true",
        )
    )
    assert opted_in.history_tools_enabled is True


def test_passthrough_config_has_no_shared_upstream_credential() -> None:
    env = http_env(
        SSE_MCP_PASSTHROUGH_AUTH="true",
        SSE_MCP_PUBLIC_URL="https://mcp.example.test/mcp",
    )
    del env["SSE_API_TOKEN"]
    config = load_config(env)
    assert config.http_auth_enabled is True
    assert config.history_tools_enabled is True
    assert str(auth_settings(config).resource_server_url) == config.public_url
    env["SSE_API_TOKEN"] = "must-not-be-shared"
    with pytest.raises(MCPConfigError, match="leave"):
        load_config(env)


def test_static_verifier_and_asgi_middleware_reject_missing_bearer() -> None:
    token = "s" * 32
    verifier = StaticTokenVerifier(token)
    assert asyncio.run(verifier.verify_token("wrong")) is None
    access = asyncio.run(verifier.verify_token(token))
    assert access is not None and access.subject == "shared-service-account"

    harness = build_harness(
        env={"SSE_MCP_TRANSPORT": "http", "SSE_MCP_AUTH_TOKEN": token}
    )
    app = harness.server.streamable_http_app()

    async def unauthenticated_post() -> tuple[int, dict[str, str]]:
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8272),
            "root_path": "",
        }
        await app(scope, receive, send)
        start = next(
            message for message in sent if message["type"] == "http.response.start"
        )
        headers = {
            key.decode("latin1").lower(): value.decode("latin1")
            for key, value in start["headers"]
        }
        return start["status"], headers

    status, headers = asyncio.run(unauthenticated_post())
    assert status == 401
    assert "bearer" in headers.get("www-authenticate", "").lower()


def test_passthrough_routes_each_context_to_its_own_upstream_history() -> None:
    config = load_config(
        {
            "SSE_API_HOST": HOST,
            "SSE_MCP_TRANSPORT": "http",
            "SSE_MCP_PASSTHROUGH_AUTH": "true",
        }
    )
    sessions: dict[str, FakeSession] = {}

    def factory(token: str) -> SSEConnection:
        session = FakeSession(
            routes={
                "search_history": ok(
                    history_body(history_entry(1, f"history of {token}"))
                )
            }
        )
        sessions[token] = session
        transport = Transport(HOST, session=session, retry_backoff=0.0)
        client = SSEClient(HOST, transport=transport, token=token)
        connection_config = replace(config, api_token=token, auth_passthrough=False)
        return SSEConnection(connection_config, client=client)

    provider = ConnectionProvider(config, factory=factory)
    try:
        for token in ("alice-token", "bob-token"):
            access = AccessToken(token=token, client_id=token, scopes=[])
            marker = auth_context_var.set(AuthenticatedUser(access))
            try:
                entries = provider.call(
                    "list_search_history",
                    lambda: provider.client.list_search_history(),
                )
            finally:
                auth_context_var.reset(marker)
            assert entries[0].query == f"history of {token}"
        assert set(sessions) == {"alice-token", "bob-token"}
        assert (
            sessions["alice-token"].calls[0].headers["Authorization"]
            == "Token alice-token"
        )
        assert (
            sessions["bob-token"].calls[0].headers["Authorization"]
            == "Token bob-token"
        )
    finally:
        provider.close()


def test_passthrough_verifier_caches_positive_and_negative_results() -> None:
    class Validator:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def validate_token(self, token: str) -> bool:
            self.calls.append(token)
            return token == "valid"

    validator = Validator()
    verifier = PassThroughTokenVerifier(validator)  # type: ignore[arg-type]

    async def exercise() -> None:
        assert await verifier.verify_token("valid") is not None
        assert await verifier.verify_token("valid") is not None
        assert await verifier.verify_token("bad") is None
        assert await verifier.verify_token("bad") is None

    asyncio.run(exercise())
    assert validator.calls == ["valid", "bad"]


# --- CLI, --check and module entry point --------------------------------------
def clean_sse_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("SSE_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSE_API_HOST", HOST)
    monkeypatch.setenv("SSE_API_TOKEN", "t")


def test_cli_values_are_validated_before_server_construction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_sse_environment(monkeypatch)
    assert main(["--transport", "http", "--port", "70000"]) == 2
    assert "SSE_MCP_HTTP_PORT" in capsys.readouterr().err
    monkeypatch.delenv("SSE_API_TOKEN")
    assert main(["--transport", "http"]) == 2
    assert "no SSE API credentials" in capsys.readouterr().err


def test_check_turns_a_tool_error_into_a_clean_cli_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness = build_harness(
        routes={
            "healthz": ok({"healthy": True}),
            "collections": api_error([{"message": "denied"}]),
        }
    )
    assert _check(harness.connection) == 1
    captured = capsys.readouterr()
    assert "FAILED" in captured.err
    assert "Traceback" not in captured.err


def test_python_m_sse_mcp_server_actually_runs_main() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "sse_mcp.server", "--version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0
    assert completed.stdout.startswith("sse-mcp ")


# --- launcher interpreter selection ------------------------------------------
@pytest.mark.skipif(os.name != "posix", reason="bash launcher")
def test_launcher_deduplicates_venvs_by_prefix_not_base_binary(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[2]
    empty = tmp_path / "empty-venv"
    valid = tmp_path / "valid-venv"
    venv.EnvBuilder(with_pip=False).create(empty)
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(valid)
    # When pytest itself runs in a venv, expose that venv's installed MCP SDK
    # to the valid child just as a CI system-site-packages environment would.
    import mcp

    sdk_parent = str(Path(mcp.__file__).resolve().parent.parent)
    site_packages = (
        valid
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    (site_packages / "pytest-environment.pth").write_text(
        sdk_parent + "\n", encoding="utf-8"
    )

    module_dir = tmp_path / "checkout" / "mcp"
    module_dir.mkdir(parents=True)
    (module_dir / "src").symlink_to(root / "mcp" / "src", target_is_directory=True)
    (module_dir / ".venv").symlink_to(valid, target_is_directory=True)
    (tmp_path / "checkout" / "sse_lib").symlink_to(
        root / "sse_lib", target_is_directory=True
    )
    launcher = module_dir / "run-server.sh"
    launcher.write_text(
        (root / "mcp" / "run-server.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "VIRTUAL_ENV": str(empty),
            "PATH": f"{empty / 'bin'}:{env.get('PATH', '')}",
            "SSE_API_HOST": HOST,
            "SSE_API_TOKEN": "t",
        }
    )
    completed = subprocess.run(
        [str(launcher), "--no-env", "--dry-run"],
        cwd=run_dir,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert str(module_dir / ".venv" / "bin" / "python3") in completed.stdout
    assert str(empty / "bin" / "python3") not in completed.stdout
