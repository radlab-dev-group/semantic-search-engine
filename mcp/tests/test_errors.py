"""
test_errors.py
--------------

Every failure the API or the transport can produce has to arrive as one
sentence which tells the model what to try next.
"""

from __future__ import annotations

from sse_lib import (
    SSEAPIError,
    SSEAuthenticationError,
    SSEConfigError,
    SSEHTTPError,
    SSETransportError,
    SSEValueError,
)
from mcp.server.mcpserver.exceptions import ToolError

from sse_mcp.errors import describe_error, tool_error


def api_error(*errors: dict) -> SSEAPIError:
    """The exception ``sse_lib`` raises for an error envelope."""
    return SSEAPIError(list(errors), endpoint="search_with_options")


def test_authentication_error() -> None:
    text = describe_error(
        SSEAuthenticationError("unauthorized", status_code=401, url="http://x/api")
    )
    assert "Authentication failed" in text
    assert "SSE_MCP_USERNAME" in text
    assert "SSE_API_PREFIX" in text


def test_forbidden_is_authentication_too() -> None:
    text = describe_error(SSEHTTPError("nope", status_code=403))
    assert "Authentication failed" in text


def test_other_http_status_keeps_it() -> None:
    text = describe_error(
        SSEHTTPError(
            "boom",
            method="POST",
            url="http://x/api/search_with_options",
            status_code=500,
            response_text="traceback" * 80,
        )
    )
    assert "HTTP 500" in text
    assert "search_with_options" in text
    assert len(text) < 700  # the body is trimmed, not pasted


def test_unreachable_api_names_the_timeout() -> None:
    text = describe_error(
        SSETransportError("Cannot reach the SSE API"), timeout=12.5
    )
    assert "12.5s" in text
    assert "healthz" in text


def test_collection_access_denied() -> None:
    text = describe_error(
        api_error(
            {
                "message": "Collection access denied",
                "error_code": "COLLECTION_ACCESS_DENIED",
            }
        ),
        collection="regulaminy",
    )
    assert "`regulaminy`" in text
    assert "list_collections" in text


def test_collection_not_found() -> None:
    text = describe_error(
        api_error(
            {"message": "No such collection", "error_code": "COLLECTION_NOT_FOUND"}
        ),
        collection="regulaminy",
    )
    assert "No such collection as `regulaminy`" in text
    assert "copy the name exactly" in text


def test_document_not_found() -> None:
    text = describe_error(
        api_error({"message": "No document", "error_code": "DOCUMENT_NOT_FOUND"})
    )
    assert "list_documents" in text


def test_query_not_found_points_at_the_history() -> None:
    text = describe_error(
        api_error({"message": "No query", "error_code": "QUERY_NOT_FOUND"})
    )
    assert "list_search_history" in text


def test_generation_failed() -> None:
    text = describe_error(
        api_error(
            {"message": "Generation failed", "error_code": "GENERATION_FAILED"}
        )
    )
    assert "list_generative_models" in text


def test_invalid_params_lists_what_is_missing() -> None:
    text = describe_error(
        api_error(
            {
                "message": "Invalid parameters",
                "error_code": "INVALID_PARAMS",
                "not_given_params": ["collection_name"],
            }
        )
    )
    assert "collection_name" in text
    assert "missing" in text


def test_plain_api_error_keeps_the_message_and_the_code() -> None:
    text = describe_error(
        api_error({"message": "Something went wrong", "error_code": "WEIRD"})
    )
    assert "Something went wrong [WEIRD]" in text


def test_value_error_is_passed_through_verbatim() -> None:
    text = describe_error(SSEValueError("query cannot be empty"))
    assert text == "query cannot be empty"


def test_config_error_names_the_environment() -> None:
    text = describe_error(SSEConfigError("api_host is required"))
    assert "SSE_API_HOST" in text


def test_an_unknown_exception_still_says_something() -> None:
    text = describe_error(RuntimeError("kaboom"))
    assert "RuntimeError: kaboom" in text


def test_tool_error_carries_the_message() -> None:
    error = tool_error("read this")
    assert isinstance(error, ToolError)
    assert str(error) == "read this"
