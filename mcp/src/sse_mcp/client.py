"""
client.py
---------

The one :class:`~sse_lib.SSEClient` of the process, and the way in.

Authentication is a username and a password: the client logs in on the first
tool call and keeps the token it gets, so a server which restarts pays for one
``POST login`` and not one per call.  A static ``SSE_API_TOKEN`` skips the
login entirely.

Every API call goes through :meth:`SSEConnection.call`, which is where the
timing, the audit log line and the mapping of an exception onto one readable
sentence live — a tool body stays three steps (args, call, projection) and
never grows its own ``try``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, TypeVar

from sse_lib import Collection, SSEClient
from mcp.server.mcpserver.exceptions import ToolError

from .config import MCPConfig
from .errors import describe_error, tool_error

logger = logging.getLogger("sse_mcp")

Result = TypeVar("Result")


class SSEConnection:
    """One client per process, logged in lazily, every call audited."""

    def __init__(
        self, config: MCPConfig, *, client: SSEClient | None = None
    ) -> None:
        self.config = config
        self._client = client or SSEClient(
            config.api_host,
            api_prefix=config.api_prefix,
            token=config.api_token or None,
            username=config.username or None,
            password=config.password or None,
            language=config.api_language,
            timeout=config.api_timeout,
            verify=config.api_verify,
        )
        self._authenticated = bool(self._client.token)

    @property
    def client(self) -> SSEClient:
        """The underlying ``sse_lib`` client."""
        return self._client

    @property
    def authenticated(self) -> bool:
        """Whether a token is already held."""
        return self._authenticated

    # --- authentication ------------------------------------------------------
    def ensure_authenticated(self) -> None:
        """Log in once, on the first call which needs a token."""
        if self._authenticated:
            return
        if not self.config.has_credentials:
            raise tool_error(
                "No credentials: set SSE_API_TOKEN, or both SSE_MCP_USERNAME "
                "and SSE_MCP_PASSWORD, and restart the server"
            )
        started = time.monotonic()
        try:
            self._client.login()
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            detail = describe_error(exc, timeout=self.config.api_timeout)
            logger.warning("login as %r failed: %s", self.config.username, detail)
            raise tool_error(
                f"Login as `{self.config.username}` failed: {detail}"
            ) from exc
        self._authenticated = True
        logger.info(
            "logged in as %s in %.0f ms",
            self.config.username,
            (time.monotonic() - started) * 1000,
        )

    # --- the audited call ----------------------------------------------------
    def call(
        self,
        tool: str,
        fn: Callable[[], Result],
        *,
        collection: str | None = None,
    ) -> Result:
        """Run one API call, log it, and turn a failure into a ``ToolError``."""
        self.ensure_authenticated()
        started = time.monotonic()
        try:
            result = fn()
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - mapped onto a sentence
            elapsed = (time.monotonic() - started) * 1000
            message = describe_error(
                exc, timeout=self.config.api_timeout, collection=collection
            )
            logger.warning("%s failed after %.0f ms: %s", tool, elapsed, message)
            raise tool_error(message) from exc
        logger.info("%s ok in %.0f ms", tool, (time.monotonic() - started) * 1000)
        return result

    # --- reads the tools need beyond one call --------------------------------
    def health(self) -> dict[str, Any]:
        """``GET healthz`` of the deployment."""
        return self._client.health()

    def describe_user(self) -> dict[str, Any]:
        """Account, organisation membership and what the account can see."""
        info: dict[str, Any] = {
            "username": self.config.username or None,
            "credential_source": self.config.credential_source,
            "api_host": self.config.api_host,
            "api_prefix": self.config.api_prefix,
            "language": self.config.api_language,
            "logged_in": self._authenticated,
        }
        collections = self.call("list_collections", self._client.list_collections)
        info["visible_collections"] = [item.name for item in collections]
        info["visible_collection_count"] = len(collections)
        try:
            members = self.call(
                "list_organisation_users", self._client.list_organisation_users
            )
        except ToolError as exc:
            # A deployment which does not serve the endpoint still has a
            # working whoami; the collections above are the point of the tool.
            logger.debug("organisation_users failed: %s", exc)
            members = []
            info["organisation_users_error"] = str(exc)
        me = next((member for member in members if member.is_self), None)
        if me is not None:
            info["display_name"] = me.display_name
            info["email"] = me.email
        info["organisation_users"] = len(members)
        return info

    def collection_of(self, query_response_id: int) -> Collection | None:
        """The collection a stored search ran in, when there is one."""
        entry = self._client.get_search_history(query_response_id)
        if not entry.collection_name:
            return None
        return self._client.get_collection(entry.collection_name)

    def close(self) -> None:
        """Close the session of the client."""
        try:
            self._client.close()
        except Exception:  # pragma: no cover - shutdown must not raise
            logger.debug("closing the SSE client failed", exc_info=True)
