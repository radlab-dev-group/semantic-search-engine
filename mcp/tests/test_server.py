"""
test_server.py
--------------

The registration itself: which tools exist, how they are annotated, and what a
call looks like from the protocol side — structured content beside the text,
an anticipated failure rather than a crash, and the command line.
"""

from __future__ import annotations

import asyncio
import io
import logging
from contextlib import redirect_stdout

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from sse_mcp.config import load_config
from sse_mcp.server import (
    DEFAULT_INSTRUCTIONS,
    _check,
    build_server,
    configure_logging,
    main,
)
from sse_mcp.tools import register_all
from support import build_harness, collections_body, ok  # noqa: E402

#: The read-only surface, and the write tools this build must not carry.
READ_TOOLS = {
    "list_collections",
    "list_documents",
    "list_categories",
    "get_document_content",
    "search",
    "rewrite_query",
    "generate_answer",
    "list_generative_models",
    "list_filter_options",
    "list_question_templates",
    "list_embedders",
    "list_rerankers",
    "list_search_history",
    "get_search",
    "whoami",
}
WRITE_TOOLS = {
    "upload_and_index_files",
    "add_and_index_texts",
    "indexing_status",
    "delete_documents",
    "delete_texts",
    "delete_collection",
    "set_documents_use_in_search",
    "rate_knowledge",
    "rate_answer",
    "delete_search_history",
}
PERSISTING_TOOLS = {"search", "generate_answer"}
COSTLY_TOOLS = {"generate_answer", "rewrite_query"}
NON_IDEMPOTENT_TOOLS = COSTLY_TOOLS | {"search"}


def tool_names(harness) -> list[str]:
    """The names the server publishes."""
    return [tool.name for tool in asyncio.run(harness.server.list_tools())]


def test_register_all_reports_every_name(harness) -> None:
    assert set(tool_names(harness)) == READ_TOOLS


def test_the_names_are_unique(harness) -> None:
    names = tool_names(harness)
    assert len(names) == len(set(names))


def test_no_write_tool_is_registered(harness) -> None:
    assert not (set(tool_names(harness)) & WRITE_TOOLS)


def test_annotations_distinguish_reads_from_history_writes(harness) -> None:
    for tool in asyncio.run(harness.server.list_tools()):
        annotations = tool.annotations
        assert annotations is not None, tool.name
        expected_read_only = tool.name not in PERSISTING_TOOLS
        assert annotations.read_only_hint is expected_read_only, tool.name
        assert annotations.destructive_hint is False, tool.name
        assert annotations.open_world_hint is True, tool.name


def test_search_and_costly_tools_are_not_idempotent(harness) -> None:
    tools = {tool.name: tool for tool in asyncio.run(harness.server.list_tools())}
    for name in NON_IDEMPOTENT_TOOLS:
        assert tools[name].annotations.idempotent_hint is False, name
    for name in READ_TOOLS - NON_IDEMPOTENT_TOOLS:
        assert tools[name].annotations.idempotent_hint is True, name


def test_every_tool_has_a_description_and_a_schema(harness) -> None:
    for tool in asyncio.run(harness.server.list_tools()):
        assert tool.description and len(tool.description) > 40, tool.name
        assert tool.title, tool.name
        schema = tool.input_schema or {}
        assert schema.get("type") == "object", tool.name
        # An output schema would make the SDK validate what the tool returned;
        # the runner answers with a CallToolResult, so there is none.
        assert tool.output_schema is None, tool.name


def test_a_call_answers_with_text_and_payload(harness) -> None:
    harness.session.routes["collections"] = ok(collections_body("alpha"))
    result = harness.call("list_collections")
    assert result.content[0].text
    assert result.structured_content["total"] == 1


def test_a_failing_call_is_an_anticipated_failure(harness) -> None:
    with pytest.raises(ToolError) as caught:
        harness.call("search", {"query": "q", "collection": "alpha"})
    # A crash would hide the message behind "Error executing tool <name>".
    assert not isinstance(caught.value, UnexpectedToolError)


def test_bad_arguments_are_rejected_by_the_schema(harness) -> None:
    with pytest.raises(ToolError):
        harness.call("get_search", {"query_response_id": "not-a-number"})
    assert harness.calls == []


def test_the_default_instructions_reach_the_client(harness) -> None:
    assert harness.server.instructions == DEFAULT_INSTRUCTIONS
    assert "list_collections" in DEFAULT_INSTRUCTIONS


def test_the_environment_can_replace_the_instructions() -> None:
    config = load_config(
        {
            "SSE_API_HOST": "http://x",
            "SSE_API_TOKEN": "t",
            "SSE_MCP_INSTRUCTIONS": "Only search alpha.",
        }
    )
    harness = build_harness()
    server = build_server(config, harness.connection)
    assert server.instructions == "Only search alpha."


def test_register_all_can_be_called_again_on_a_fresh_server() -> None:
    harness = build_harness()
    server = build_server(harness.config, harness.connection)
    names = register_all(server, harness.config, harness.connection)
    assert set(names) == READ_TOOLS


def test_configure_logging_sends_the_log_to_stderr() -> None:
    configure_logging("DEBUG")
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert any(
        getattr(handler, "stream", None) is not None for handler in root.handlers
    )


def test_main_reports_a_broken_configuration(monkeypatch, capsys) -> None:
    for name in (
        "SSE_API_HOST",
        "SSE_API_TOKEN",
        "SSE_MCP_USERNAME",
        "SSE_MCP_PASSWORD",
        "SSE_MCP_TRANSPORT",
    ):
        monkeypatch.delenv(name, raising=False)
    assert main([]) == 2
    assert "SSE_API_HOST" in capsys.readouterr().err


def test_main_reports_a_malformed_upstream_url_without_a_traceback(
    monkeypatch, capsys
) -> None:
    monkeypatch.setenv("SSE_API_HOST", "http://[::1")
    monkeypatch.setenv("SSE_API_TOKEN", "t")
    monkeypatch.setenv("SSE_MCP_TRANSPORT", "stdio")
    assert main([]) == 2
    error = capsys.readouterr().err
    assert "could not initialise the upstream client" in error
    assert "Traceback" not in error


def test_main_accepts_the_version_flag(capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert "sse-mcp" in capsys.readouterr().out


def test_check_probes_the_deployment() -> None:
    harness = build_harness(
        routes={
            "healthz": ok({"status": "ok"}),
            "collections": ok(collections_body("alpha", "beta")),
        }
    )
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = _check(harness.connection)
    assert code == 0
    assert "alpha" in buffer.getvalue()


def test_check_reports_an_api_which_does_not_answer() -> None:
    def refused(method: str, url: str, kwargs: dict) -> object:
        raise ConnectionRefusedError("refused")

    harness = build_harness(handler=refused)
    assert _check(harness.connection) == 1
