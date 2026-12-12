"""
config.py
---------

Configuration of the MCP server, read and validated once at startup.

Command-line overrides are merged into the environment *before*
:func:`load_config`, so an override cannot bypass a range check or an HTTP
security rule.  No secret is included in :meth:`MCPConfig.describe`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Final, Literal, Mapping
from urllib.parse import urlsplit

SERVER_NAME = "sse"

STDIO: Final[Literal["stdio"]] = "stdio"
STREAMABLE_HTTP: Final[Literal["streamable-http"]] = "streamable-http"
TRANSPORTS = {
    "stdio": STDIO,
    "http": STREAMABLE_HTTP,
    "streamable-http": STREAMABLE_HTTP,
}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MIN_AUTH_TOKEN_CHARS = 32

AVAILABLE_LANGUAGES = ("pl", "en")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
TRUE_VALUES = ("1", "true", "yes", "on")
FALSE_VALUES = ("0", "false", "no", "off")


class MCPConfigError(ValueError):
    """A configuration value is missing, unparsable or out of range."""


@dataclass(frozen=True)
class MCPConfig:
    """Everything the server reads, resolved once."""

    # --- the SSE API ---------------------------------------------------------
    api_host: str
    api_prefix: str = "api"
    api_token: str = ""
    api_language: str = "pl"
    api_timeout: float = 60.0
    api_verify: bool = True

    # --- the MCP server ------------------------------------------------------
    transport: str = STDIO
    http_host: str = "127.0.0.1"
    http_port: int = 8272
    http_path: str = "/mcp"
    http_public_url: str = ""

    # --- credentials of the upstream API ------------------------------------
    username: str = ""
    password: str = ""

    # --- authentication of MCP clients --------------------------------------
    auth_token: str = ""
    auth_passthrough: bool = False
    allow_unauthenticated_http: bool = False
    allow_shared_history: bool = False

    # --- what the tools expose ----------------------------------------------
    default_collection: str = ""
    allow_collections: tuple[str, ...] = ()
    max_results: int = 8
    max_chars_per_hit: int = 1200
    max_document_chars: int = 8000
    total_char_budget: int = 12000
    max_history_entries: int = 20
    percentage_rank_mass: float = 40.0
    default_generative_model: str = ""
    verbose: bool = False
    #: Compatibility switch for pre-0.1.10 engines.  Current engines use the
    #: detected question language only for the PostgreSQL FTS configuration,
    #: never as a filter on the language of indexed chunks.
    ignore_question_lang_detect: bool = False

    # --- operations ----------------------------------------------------------
    log_level: str = "INFO"
    instructions: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_token(self) -> bool:
        return bool(self.api_token)

    @property
    def has_credentials(self) -> bool:
        return bool(self.username and self.password)

    @property
    def credential_source(self) -> str:
        if self.auth_passthrough:
            return "client bearer token"
        if self.has_token:
            return "token"
        if self.has_credentials:
            return "username/password"
        return "none"

    @property
    def is_http(self) -> bool:
        return self.transport == STREAMABLE_HTTP

    @property
    def is_loopback_http(self) -> bool:
        return self.http_host.strip("[]").lower() in LOOPBACK_HOSTS

    @property
    def http_auth_enabled(self) -> bool:
        return self.is_http and bool(self.auth_token or self.auth_passthrough)

    @property
    def http_auth_mode(self) -> str:
        if not self.is_http:
            return "stdio"
        if self.auth_passthrough:
            return "passthrough"
        if self.auth_token:
            return "static-token"
        if self.allow_unauthenticated_http:
            return "external-proxy"
        return "none"

    @property
    def history_tools_enabled(self) -> bool:
        """Whether callers have an isolated upstream identity for stored IDs."""
        return not self.is_http or self.auth_passthrough or self.allow_shared_history

    @property
    def public_url(self) -> str:
        """External resource URL, or the local URL of a loopback server."""
        if self.http_public_url:
            return self.http_public_url
        host = self.http_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.http_port}{self.http_path}"

    def cap_results(self, requested: int | None) -> int:
        if requested is None:
            return self.max_results
        return max(1, min(int(requested), self.max_results))

    def collection_allowed(self, name: str) -> bool:
        if not self.allow_collections:
            return True
        return name in self.allow_collections

    def describe(self) -> str:
        """One line for the startup log: no token and no password."""
        return (
            f"host={self.api_host} prefix={self.api_prefix} "
            f"language={self.api_language} timeout={self.api_timeout:g}s "
            f"credentials={self.credential_source} transport={self.transport} "
            f"http_auth={self.http_auth_mode} max_results={self.max_results}"
        )


# --- environment helpers -----------------------------------------------------
def _text(env: Mapping[str, str], name: str, default: str = "") -> str:
    value = env.get(name)
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


def _number(
    env: Mapping[str, str],
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
    whole: bool = False,
) -> float:
    raw = _text(env, name)
    if not raw:
        return default
    try:
        value = int(raw) if whole else float(raw)
    except ValueError as exc:
        raise MCPConfigError(f"{name} has to be a number, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        kind = "integer" if whole else "number"
        raise MCPConfigError(
            f"{name} has to be a {kind} between {minimum:g} and {maximum:g}, "
            f"got {raw!r}"
        )
    return float(value)


def _flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _text(env, name).lower()
    if not raw:
        return default
    if raw in TRUE_VALUES:
        return True
    if raw in FALSE_VALUES:
        return False
    raise MCPConfigError(
        f"{name} has to be one of {list(TRUE_VALUES + FALSE_VALUES)}, got {raw!r}"
    )


def _csv(value: str) -> tuple[str, ...]:
    names: list[str] = []
    for entry in str(value or "").split(","):
        name = entry.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def _http_url(raw: str, name: str) -> str:
    """Validate an HTTP(S) URL without credentials, query or fragment."""
    try:
        parts = urlsplit(raw)
        # `port` is parsed lazily by urllib; force its range/syntax check.
        _ = parts.port
    except ValueError as exc:
        raise MCPConfigError(f"{name} is not a valid HTTP(S) URL: {exc}") from exc
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in raw
        )
    ):
        raise MCPConfigError(
            f"{name} has to be an http(s) URL without credentials, whitespace, "
            f"controls, query or fragment, got {raw!r}"
        )
    return raw.rstrip("/") if not parts.path else raw


def load_config(environ: Mapping[str, str] | None = None) -> MCPConfig:
    """Read and validate the complete configuration, failing closed."""
    env = os.environ if environ is None else environ
    warnings: list[str] = []

    api_host = _text(env, "SSE_API_HOST")
    if not api_host:
        raise MCPConfigError(
            "SSE_API_HOST is required — the base URL of the SSE API "
            "(http://localhost:8271 in development, http://api:8000 inside "
            "compose, https://<host> behind nginx)"
        )
    api_prefix = _text(env, "SSE_API_PREFIX", "api").strip("/")
    if not api_prefix:
        raise MCPConfigError("SSE_API_PREFIX cannot be empty")
    api_language = _text(env, "SSE_API_LANGUAGE", "pl").lower()
    if api_language not in AVAILABLE_LANGUAGES:
        raise MCPConfigError(
            f"SSE_API_LANGUAGE has to be one of {list(AVAILABLE_LANGUAGES)}, "
            f"got {api_language!r}"
        )
    api_timeout = _number(env, "SSE_API_TIMEOUT", 60.0, minimum=0.1, maximum=3600.0)
    api_verify = _flag(env, "SSE_API_VERIFY", True)

    transport_raw = _text(env, "SSE_MCP_TRANSPORT", STDIO).lower()
    transport = TRANSPORTS.get(transport_raw)
    if transport is None:
        raise MCPConfigError(
            f"SSE_MCP_TRANSPORT has to be one of {sorted(TRANSPORTS)}, "
            f"got {transport_raw!r}"
        )
    is_http = transport == STREAMABLE_HTTP
    http_host = _text(env, "SSE_MCP_HTTP_HOST", "127.0.0.1")
    http_port = int(
        _number(
            env, "SSE_MCP_HTTP_PORT", 8272.0, minimum=1, maximum=65535, whole=True
        )
    )
    http_path = "/" + _text(env, "SSE_MCP_HTTP_PATH", "/mcp").strip("/")
    http_public_url = _text(env, "SSE_MCP_PUBLIC_URL")
    if http_public_url:
        http_public_url = _http_url(http_public_url, "SSE_MCP_PUBLIC_URL")

    api_token = _text(env, "SSE_API_TOKEN")
    username = _text(env, "SSE_MCP_USERNAME")
    password = _text(env, "SSE_MCP_PASSWORD")
    auth_token = _text(env, "SSE_MCP_AUTH_TOKEN")
    auth_passthrough = _flag(env, "SSE_MCP_PASSTHROUGH_AUTH", False)
    allow_unauthenticated = _flag(env, "SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP", False)
    allow_shared_history = _flag(env, "SSE_MCP_ALLOW_SHARED_HISTORY", False)

    if auth_token and len(auth_token) < MIN_AUTH_TOKEN_CHARS:
        raise MCPConfigError(
            f"SSE_MCP_AUTH_TOKEN needs at least {MIN_AUTH_TOKEN_CHARS} "
            "characters; generate one with `openssl rand -hex 32`"
        )
    if auth_token and auth_passthrough:
        raise MCPConfigError(
            "set only one of SSE_MCP_AUTH_TOKEN and SSE_MCP_PASSTHROUGH_AUTH"
        )
    if allow_unauthenticated and (auth_token or auth_passthrough):
        raise MCPConfigError(
            "SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP conflicts with MCP bearer auth"
        )
    if not is_http and auth_passthrough:
        raise MCPConfigError("SSE_MCP_PASSTHROUGH_AUTH requires HTTP transport")
    if not is_http and auth_token:
        warnings.append("SSE_MCP_AUTH_TOKEN is ignored over stdio")
    if auth_passthrough and (api_token or username or password):
        raise MCPConfigError(
            "SSE_MCP_PASSTHROUGH_AUTH uses each client's token: leave "
            "SSE_API_TOKEN, SSE_MCP_USERNAME and SSE_MCP_PASSWORD unset"
        )

    is_loopback = http_host.strip("[]").lower() in LOOPBACK_HOSTS
    if (
        is_http
        and not is_loopback
        and not allow_unauthenticated
        and not (auth_token or auth_passthrough)
    ):
        raise MCPConfigError(
            f"SSE_MCP_HTTP_HOST={http_host!r} publishes an unauthenticated "
            "server: set SSE_MCP_AUTH_TOKEN, enable "
            "SSE_MCP_PASSTHROUGH_AUTH, or explicitly set "
            "SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP=true only behind an "
            "authenticating proxy/firewall"
        )
    if is_http and not is_loopback and (auth_token or auth_passthrough):
        if not http_public_url:
            raise MCPConfigError(
                "SSE_MCP_PUBLIC_URL is required for authenticated HTTP on a "
                "non-loopback bind, e.g. https://sse.example.com/mcp"
            )
        if urlsplit(http_public_url).scheme != "https":
            raise MCPConfigError(
                "SSE_MCP_PUBLIC_URL must use https:// for authenticated HTTP "
                "on a non-loopback bind; plain HTTP would expose bearer tokens"
            )
    if is_http and allow_unauthenticated and not is_loopback:
        warnings.append(
            "HTTP client authentication is delegated entirely to the "
            "reverse proxy/firewall (SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP=true)"
        )
    if is_http and not auth_passthrough:
        if allow_shared_history:
            warnings.append(
                "shared-account HTTP exposes one common search history and "
                "stored query ids to every caller"
            )
        else:
            warnings.append(
                "shared-account HTTP disables list_search_history, get_search "
                "and generate_answer; use SSE_MCP_PASSTHROUGH_AUTH=true for "
                "per-user history/RAG or explicitly opt in with "
                "SSE_MCP_ALLOW_SHARED_HISTORY=true"
            )

    if not auth_passthrough and not api_token and not (username and password):
        message = (
            "no SSE API credentials: set SSE_API_TOKEN, or both "
            "SSE_MCP_USERNAME and SSE_MCP_PASSWORD"
        )
        if is_http:
            raise MCPConfigError(f"SSE_MCP_TRANSPORT=http and {message}")
        warnings.append(f"{message} — the first tool call will answer 401")

    log_level = _text(env, "SSE_MCP_LOG_LEVEL", "INFO").upper()
    if log_level not in LOG_LEVELS:
        raise MCPConfigError(
            f"SSE_MCP_LOG_LEVEL has to be one of {list(LOG_LEVELS)}, "
            f"got {log_level!r}"
        )
    allow_collections = _csv(_text(env, "SSE_MCP_ALLOW_COLLECTIONS"))
    default_collection = _text(env, "SSE_MCP_DEFAULT_COLLECTION")
    if (
        default_collection
        and allow_collections
        and default_collection not in allow_collections
    ):
        raise MCPConfigError(
            "SSE_MCP_DEFAULT_COLLECTION must be named by "
            "SSE_MCP_ALLOW_COLLECTIONS"
        )

    return MCPConfig(
        api_host=api_host,
        api_prefix=api_prefix,
        api_token=api_token,
        api_language=api_language,
        api_timeout=api_timeout,
        api_verify=api_verify,
        transport=transport,
        http_host=http_host,
        http_port=http_port,
        http_path=http_path,
        http_public_url=http_public_url,
        username=username,
        password=password,
        auth_token=auth_token,
        auth_passthrough=auth_passthrough,
        allow_unauthenticated_http=allow_unauthenticated,
        allow_shared_history=allow_shared_history,
        default_collection=default_collection,
        allow_collections=allow_collections,
        max_results=int(
            _number(
                env, "SSE_MCP_MAX_RESULTS", 8.0, minimum=1, maximum=100, whole=True
            )
        ),
        max_chars_per_hit=int(
            _number(
                env,
                "SSE_MCP_MAX_CHARS_PER_HIT",
                1200.0,
                minimum=32,
                maximum=100000,
                whole=True,
            )
        ),
        max_document_chars=int(
            _number(
                env,
                "SSE_MCP_MAX_DOCUMENT_CHARS",
                8000.0,
                minimum=100,
                maximum=1000000,
                whole=True,
            )
        ),
        total_char_budget=int(
            _number(
                env,
                "SSE_MCP_TOTAL_CHAR_BUDGET",
                12000.0,
                minimum=100,
                maximum=10000000,
                whole=True,
            )
        ),
        max_history_entries=int(
            _number(
                env,
                "SSE_MCP_MAX_HISTORY_ENTRIES",
                20.0,
                minimum=1,
                maximum=200,
                whole=True,
            )
        ),
        percentage_rank_mass=_number(
            env, "SSE_MCP_PERCENTAGE_RANK_MASS", 40.0, minimum=0.0, maximum=100.0
        ),
        default_generative_model=_text(env, "SSE_MCP_DEFAULT_GENERATIVE_MODEL"),
        verbose=_flag(env, "SSE_MCP_VERBOSE", False),
        ignore_question_lang_detect=_flag(
            env, "SSE_MCP_IGNORE_QUESTION_LANG_DETECT", False
        ),
        log_level=log_level,
        instructions=_text(env, "SSE_MCP_INSTRUCTIONS"),
        warnings=tuple(warnings),
    )
