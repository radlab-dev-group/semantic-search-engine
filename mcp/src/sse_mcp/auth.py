"""
auth.py
-------

Bearer authentication of MCP clients (distinct from upstream SSE credentials).

``StaticTokenVerifier`` protects a single-trust-domain deployment which uses a
service account upstream.  ``PassThroughTokenVerifier`` validates each caller's
token against SSE and lets ``ConnectionProvider`` run every tool as that caller.
Neither verifier logs a bearer token.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections import OrderedDict

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

from .client import ConnectionProvider
from .config import MCPConfig


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class StaticTokenVerifier:
    """Constant-time comparison against ``SSE_MCP_AUTH_TOKEN``."""

    def __init__(self, expected: str) -> None:
        self._expected = hashlib.sha256(expected.encode("utf-8")).digest()

    async def verify_token(self, token: str) -> AccessToken | None:
        candidate = hashlib.sha256(token.encode("utf-8")).digest()
        if not secrets.compare_digest(candidate, self._expected):
            return None
        return AccessToken(
            token=token,
            client_id="sse-mcp-static-client",
            subject="shared-service-account",
            scopes=[],
        )


class PassThroughTokenVerifier:
    """Validate caller SSE tokens, with short positive/negative caches."""

    def __init__(
        self,
        connections: ConnectionProvider,
        *,
        positive_ttl: float = 60.0,
        negative_ttl: float = 5.0,
        max_cache_entries: int = 1024,
    ) -> None:
        self._connections = connections
        self._positive_ttl = positive_ttl
        self._negative_ttl = negative_ttl
        self._max_entries = max_cache_entries
        self._valid_until: OrderedDict[str, float] = OrderedDict()
        self._invalid_until: OrderedDict[str, float] = OrderedDict()
        self._lock = asyncio.Lock()

    @staticmethod
    def _remember(
        cache: OrderedDict[str, float], key: str, deadline: float, maximum: int
    ) -> None:
        cache[key] = deadline
        cache.move_to_end(key)
        while len(cache) > maximum:
            cache.popitem(last=False)

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token.strip():
            return None
        key = _digest(token)
        now = time.monotonic()
        async with self._lock:
            valid_until = self._valid_until.get(key, 0.0)
            if valid_until > now:
                return self._access(token, key)
            invalid_until = self._invalid_until.get(key, 0.0)
            if invalid_until > now:
                return None

        valid = await asyncio.to_thread(self._connections.validate_token, token)
        now = time.monotonic()
        async with self._lock:
            if valid:
                self._invalid_until.pop(key, None)
                self._remember(
                    self._valid_until,
                    key,
                    now + self._positive_ttl,
                    self._max_entries,
                )
            else:
                self._valid_until.pop(key, None)
                self._remember(
                    self._invalid_until,
                    key,
                    now + self._negative_ttl,
                    self._max_entries,
                )
        return self._access(token, key) if valid else None

    @staticmethod
    def _access(token: str, key: str) -> AccessToken:
        return AccessToken(
            token=token,
            client_id="sse-mcp-passthrough-client",
            subject=key,
            scopes=[],
        )


def auth_settings(config: MCPConfig) -> AuthSettings | None:
    """Resource-server settings of the SDK, or ``None`` for proxy/stdio."""
    if not config.http_auth_enabled:
        return None
    # Static-header deployments do not run an OAuth authorization server;
    # the SDK nevertheless requires a syntactic issuer URL.  Token validation
    # stays Bearer-based and this server publishes no authorization endpoint.
    resource = AnyHttpUrl(config.public_url)
    return AuthSettings(
        issuer_url=resource,
        resource_server_url=resource,
        validate_token_resource=False,
        required_scopes=[],
    )


def token_verifier(
    config: MCPConfig, connections: ConnectionProvider
) -> TokenVerifier | None:
    if not config.http_auth_enabled:
        return None
    if config.auth_passthrough:
        return PassThroughTokenVerifier(connections)
    return StaticTokenVerifier(config.auth_token)
