"""
client.py
---------

Upstream SSE connections and the audited call boundary.

Stdio and static-token HTTP use one lazily authenticated ``SSEConnection``.
``SSE_MCP_PASSTHROUGH_AUTH`` instead keeps a bounded LRU pool keyed by the
hash of each MCP caller's bearer token, so upstream permissions and search
history stay isolated per caller.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol, TypeVar

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver.exceptions import ToolError
from sse_lib import (
    Collection,
    SSEAuthenticationError,
    SSEClient,
    SSEHTTPError,
)

from .config import MCPConfig
from .errors import describe_error, tool_error

logger = logging.getLogger("sse_mcp")
Result = TypeVar("Result")


class ConnectionLike(Protocol):
    """The surface the tool builders need from a connection or its router."""

    @property
    def config(self) -> MCPConfig: ...

    @property
    def client(self) -> SSEClient: ...

    @property
    def authenticated(self) -> bool: ...

    def ensure_authenticated(self) -> None: ...

    def call(
        self,
        tool: str,
        fn: Callable[[], Result],
        *,
        collection: str | None = None,
    ) -> Result: ...

    def health(self) -> dict[str, Any]: ...

    def describe_user(self) -> dict[str, Any]: ...

    def collection_of(self, query_response_id: int) -> Collection | None: ...

    def close(self) -> None: ...


class SSEConnection:
    """One upstream client, logged in lazily under a thread-safe guard."""

    def __init__(
        self, config: MCPConfig, *, client: SSEClient | None = None
    ) -> None:
        self._config = config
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
        self._login_lock = threading.Lock()

    @property
    def config(self) -> MCPConfig:
        return self._config

    @property
    def client(self) -> SSEClient:
        return self._client

    @property
    def authenticated(self) -> bool:
        return self._authenticated

    def ensure_authenticated(self) -> None:
        """Log in once; concurrent first calls do not race several logins."""
        if self._authenticated:
            return
        with self._login_lock:
            if self._authenticated:
                return
            if not self.config.has_credentials:
                raise tool_error(
                    "No credentials: set SSE_API_TOKEN, or both "
                    "SSE_MCP_USERNAME and SSE_MCP_PASSWORD, and restart "
                    "the server"
                )
            started = time.monotonic()
            try:
                self._client.login()
            except Exception as exc:  # noqa: BLE001 - mapped for the model
                detail = describe_error(exc, timeout=self.config.api_timeout)
                logger.warning(
                    "login as %r failed: %s", self.config.username, detail
                )
                raise tool_error(
                    f"Login as `{self.config.username}` failed: {detail}"
                ) from exc
            self._authenticated = True
            logger.info(
                "logged in as %s in %.0f ms",
                self.config.username,
                (time.monotonic() - started) * 1000,
            )

    def call(
        self,
        tool: str,
        fn: Callable[[], Result],
        *,
        collection: str | None = None,
    ) -> Result:
        """Run one API call, audit it and map a failure onto ``ToolError``."""
        self.ensure_authenticated()
        started = time.monotonic()
        try:
            result = fn()
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - mapped onto a sentence
            if self.config.has_credentials and (
                isinstance(exc, SSEAuthenticationError)
                or (isinstance(exc, SSEHTTPError) and exc.status_code in (401, 403))
            ):
                # Do not leave a long-lived server pinned to a token which
                # failed even after sse_lib's single recovery attempt.
                self._authenticated = False
                self._client.set_token(None)
            elapsed = (time.monotonic() - started) * 1000
            message = describe_error(
                exc, timeout=self.config.api_timeout, collection=collection
            )
            logger.warning("%s failed after %.0f ms: %s", tool, elapsed, message)
            raise tool_error(message) from exc
        logger.info("%s ok in %.0f ms", tool, (time.monotonic() - started) * 1000)
        return result

    def health(self) -> dict[str, Any]:
        return self._client.health()

    def describe_user(self) -> dict[str, Any]:
        """Account and only those collections the MCP allowlist exposes."""
        info: dict[str, Any] = {
            "username": self.config.username or None,
            "credential_source": self.config.credential_source,
            "api_host": self.config.api_host,
            "api_prefix": self.config.api_prefix,
            "language": self.config.api_language,
            "logged_in": self._authenticated,
        }
        collections = self.call("list_collections", self._client.list_collections)
        visible = [
            item.name
            for item in collections
            if self.config.collection_allowed(item.name)
        ]
        info["visible_collections"] = visible
        info["visible_collection_count"] = len(visible)
        try:
            members = self.call(
                "list_organisation_users", self._client.list_organisation_users
            )
        except ToolError as exc:
            logger.debug("organisation_users failed: %s", exc)
            members = []
            info["organisation_users_error"] = str(exc)
        me = next((member for member in members if member.is_self), None)
        if me is not None:
            info["display_name"] = me.display_name
            info["email"] = me.email
            if not info["username"]:
                info["username"] = me.username
        info["organisation_users"] = len(members)
        return info

    def collection_of(self, query_response_id: int) -> Collection | None:
        """The primary collection of a stored search, through the audit path."""
        entry = self.call(
            "get_search_history",
            lambda: self._client.get_search_history(query_response_id),
        )
        if not entry.collection_name:
            return None
        return self.call(
            "get_collection",
            lambda: self._client.get_collection(entry.collection_name or ""),
            collection=entry.collection_name,
        )

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # pragma: no cover - shutdown must not raise
            logger.debug("closing the SSE client failed", exc_info=True)


@dataclass
class _PoolEntry:
    connection: SSEConnection
    last_used: float


class ConnectionProvider:
    """Route a tool call to the shared or caller-owned ``SSEConnection``."""

    def __init__(
        self,
        config: MCPConfig,
        default: SSEConnection | None = None,
        *,
        max_entries: int = 128,
        idle_timeout: float = 900.0,
        factory: Callable[[str], SSEConnection] | None = None,
    ) -> None:
        self._config = config
        self._default = default
        self._max_entries = max(1, max_entries)
        self._idle_timeout = idle_timeout
        self._factory = factory or self._new_connection
        self._pool: dict[str, _PoolEntry] = {}
        self._lock = threading.Lock()
        self._closed = False

    @property
    def config(self) -> MCPConfig:
        return self._config

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _new_connection(self, token: str) -> SSEConnection:
        config = replace(
            self.config,
            api_token=token,
            username="",
            # Intentionally erase the shared password in passthrough mode.
            password="",  # nosec B106
            auth_token="",
            auth_passthrough=False,
        )
        return SSEConnection(config)

    def _for_token(self, token: str) -> SSEConnection:
        if self._closed:
            raise tool_error("The MCP server is shutting down")
        key = self._key(token)
        now = time.monotonic()
        evicted: list[SSEConnection] = []
        with self._lock:
            entry = self._pool.get(key)
            if entry is not None and now - entry.last_used <= self._idle_timeout:
                entry.last_used = now
                return entry.connection
            if entry is not None:
                evicted.append(self._pool.pop(key).connection)
            expired = [
                pool_key
                for pool_key, candidate in self._pool.items()
                if now - candidate.last_used > self._idle_timeout
            ]
            for pool_key in expired:
                evicted.append(self._pool.pop(pool_key).connection)
            while len(self._pool) >= self._max_entries:
                oldest = min(self._pool, key=lambda k: self._pool[k].last_used)
                evicted.append(self._pool.pop(oldest).connection)
            connection = self._factory(token)
            self._pool[key] = _PoolEntry(connection, now)
        for old in evicted:
            old.close()
        return connection

    def current(self) -> SSEConnection:
        if not self.config.auth_passthrough:
            if self._default is None:
                raise RuntimeError("shared SSEConnection is not configured")
            return self._default
        access = get_access_token()
        if access is None or not access.token:
            raise tool_error("A caller Bearer token is required over HTTP")
        return self._for_token(access.token)

    def validate_token(self, token: str) -> bool:
        """Authenticate a passthrough token against the upstream API."""
        try:
            connection = self._for_token(token)
            connection.call("authenticate", connection.client.list_collections)
        except Exception:  # noqa: BLE001 - auth middleware answers 401/503
            logger.debug("passthrough bearer token was rejected")
            return False
        return True

    @property
    def client(self) -> SSEClient:
        return self.current().client

    @property
    def authenticated(self) -> bool:
        return self.current().authenticated

    def ensure_authenticated(self) -> None:
        self.current().ensure_authenticated()

    def call(
        self,
        tool: str,
        fn: Callable[[], Result],
        *,
        collection: str | None = None,
    ) -> Result:
        return self.current().call(tool, fn, collection=collection)

    def health(self) -> dict[str, Any]:
        return self.current().health()

    def describe_user(self) -> dict[str, Any]:
        return self.current().describe_user()

    def collection_of(self, query_response_id: int) -> Collection | None:
        return self.current().collection_of(query_response_id)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            connections = [entry.connection for entry in self._pool.values()]
            self._pool.clear()
        if self._default is not None:
            self._default.close()
        for connection in connections:
            connection.close()
