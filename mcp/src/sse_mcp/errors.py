"""
errors.py
---------

Every failure becomes one readable sentence.

``sse_lib`` raises :class:`~sse_lib.exceptions.SSEAPIError` for the business
errors the backend reports with ``{"status": false, ...}``, and the transport
errors for a non-2xx status, a refused connection or a timeout.  An MCP client
shows the model whatever a tool returns as an ``isError`` result, so a stack
trace is worthless there and a hint is worth a retry.  Each branch below says
what to do next.

The SDK only passes a message through when the tool raises ``ToolError`` —
anything else is logged as a crash and the model sees the generic ``Error
executing tool <name>``.  :func:`tool_error` is the one place tools build it.
"""

from __future__ import annotations

from sse_lib import (
    SSEAPIError,
    SSEAuthenticationError,
    SSEConfigError,
    SSEError,
    SSEHTTPError,
    SSETransportError,
    SSEValueError,
)
from sse_lib.exceptions import MESSAGE_KEY
from mcp.server.mcpserver.exceptions import ToolError

#: Error codes of the backend which a tool can answer for itself.
COLLECTION_ACCESS_DENIED = "COLLECTION_ACCESS_DENIED"
COLLECTION_NOT_FOUND = "COLLECTION_NOT_FOUND"
DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
QUERY_NOT_FOUND = "QUERY_NOT_FOUND"
GENERATION_FAILED = "GENERATION_FAILED"
RESPONSE_ACCESS_DENIED = "RESPONSE_ACCESS_DENIED"
ANSWER_ACCESS_DENIED = "ANSWER_ACCESS_DENIED"
INVALID_PARAMS = "INVALID_PARAMS"

RESPONSE_TEXT_LIMIT = 400


def tool_error(message: str) -> ToolError:
    """Wrap a message so the model reads it instead of a generic failure."""
    return ToolError(message)


def describe_error(
    exc: BaseException,
    *,
    timeout: float = 60.0,
    collection: str | None = None,
) -> str:
    """One sentence for ``exc``, naming the variable or tool to look at.

    ``collection`` is the collection the call was aimed at, when the caller
    knows it: two of the backend's error codes are far more useful with it.
    """
    if isinstance(exc, SSEAuthenticationError) or (
        isinstance(exc, SSEHTTPError) and exc.status_code in (401, 403)
    ):
        return _authentication()
    if isinstance(exc, SSEHTTPError):
        return _http_status(exc)
    if isinstance(exc, SSETransportError):
        return _unreachable(exc, timeout=timeout)
    if isinstance(exc, SSEAPIError):
        return _api_error(exc, timeout=timeout, collection=collection)
    if isinstance(exc, SSEValueError):
        # A validator of sse_lib already words it for the caller.
        return str(exc)
    if isinstance(exc, SSEConfigError):
        return (
            f"The server is misconfigured: {exc} — check the environment "
            "(SSE_API_HOST, SSE_API_PREFIX, SSE_MCP_TRANSPORT)"
        )
    if isinstance(exc, SSEError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


# --- one branch each ---------------------------------------------------------
def _authentication() -> str:
    return (
        "Authentication failed (401/403): the token expired, or the account "
        "cannot log in — check SSE_MCP_USERNAME and SSE_MCP_PASSWORD (or "
        "SSE_API_TOKEN), and that SSE_API_PREFIX matches the deployment"
    )


def _http_status(exc: SSEHTTPError) -> str:
    detail = _trim(exc.response_text or "")
    where = f" on {exc.method or 'REQUEST'} {exc.url}" if exc.url else ""
    message = f"The SSE API answered HTTP {exc.status_code}{where}"
    if exc.message:
        message += f": {exc.message}"
    if detail:
        message += f" — {detail}"
    return message


def _unreachable(exc: BaseException, *, timeout: float) -> str:
    return (
        f"The SSE API did not answer within {timeout:g}s (or refused the "
        f"connection): {exc} — check SSE_API_HOST, that the API is running "
        "(/api/healthz) and that the model service is up"
    )


def _api_error(exc: SSEAPIError, *, timeout: float, collection: str | None) -> str:
    names = set(exc.error_names)
    missing = exc.not_given_params
    messages = [
        str(error.get(MESSAGE_KEY) or "").strip()
        for error in exc.errors
        if str(error.get(MESSAGE_KEY) or "").strip()
    ]
    verbatim = "; ".join(messages)

    if COLLECTION_ACCESS_DENIED in names:
        return (
            f"Collection `{collection or '?'}` is not visible to this account"
            + (f" ({verbatim})" if verbatim else "")
            + " — call `list_collections` for the collections this account "
            "can see"
        )
    if COLLECTION_NOT_FOUND in names:
        return (
            f"No such collection as `{collection or '?'}`"
            + (f" ({verbatim})" if verbatim else "")
            + " — call `list_collections` and copy the name exactly"
        )
    if DOCUMENT_NOT_FOUND in names:
        return (
            "No such document in this collection"
            + (f" ({verbatim})" if verbatim else "")
            + " — call `list_documents` for the names it holds"
        )
    if QUERY_NOT_FOUND in names or RESPONSE_ACCESS_DENIED in names:
        return (
            "No stored search with that `query_response_id` (or it belongs to "
            "another account)"
            + (f" ({verbatim})" if verbatim else "")
            + " — call `list_search_history` for the ids that exist"
        )
    if ANSWER_ACCESS_DENIED in names:
        return (
            "That answer belongs to another account — call "
            "`list_search_history` for the ones this account owns"
        )
    if GENERATION_FAILED in names:
        return (
            f"Generation failed{f' ({verbatim})' if verbatim else ''} — check "
            "that the generative model is configured (`list_generative_models`) "
            "and that the LLM router answers"
        )
    if INVALID_PARAMS in names and missing:
        return f"The API rejected the arguments: missing {', '.join(missing)}" + (
            f" ({verbatim})" if verbatim else ""
        )
    if verbatim:
        codes = ", ".join(sorted(names))
        return f"{verbatim} [{codes}]" if codes else verbatim
    return str(exc)


def _trim(text: str, limit: int = RESPONSE_TEXT_LIMIT) -> str:
    """First line of a response body, cut to ``limit`` characters."""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[:limit].rstrip() + "…"
