"""
config.py
---------

Configuration of the MCP server, read from the environment once at startup.

``sse_lib`` knows ``SSE_API_HOST``, ``SSE_API_PREFIX``, ``SSE_API_TOKEN``,
``SSE_API_LANGUAGE`` and ``SSE_API_TIMEOUT``; this module reads the same names
(and hands them to the client explicitly, so the values are validated before
anything is sent) together with every ``SSE_MCP_*`` knob.  All of the
validation lives here: a bad value fails with one sentence naming the
offending variable instead of a traceback on the first tool call.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

#: Name the server reports over MCP and the one every log line carries.
SERVER_NAME = "sse"

#: The two transports and the aliases a client configuration may use.
STDIO = "stdio"
STREAMABLE_HTTP = "streamable-http"
TRANSPORTS = {
    "stdio": STDIO,
    "http": STREAMABLE_HTTP,
    "streamable-http": STREAMABLE_HTTP,
}

#: ``sse_api.core.constants.AVAILABLE_LANGUAGES``.
AVAILABLE_LANGUAGES = ("pl", "en")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
TRUE_VALUES = ("1", "true", "yes", "on")
FALSE_VALUES = ("0", "false", "no", "off")


class MCPConfigError(ValueError):
    """A configuration value is missing, unparsable or out of range."""


@dataclass(frozen=True)
class MCPConfig:
    """Everything the server reads, resolved once."""

    # --- the SSE API (the names sse_lib reads itself) ------------------------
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

    # --- credentials ---------------------------------------------------------
    username: str = ""
    password: str = ""

    # --- what the tools expose ----------------------------------------------
    default_collection: str = ""
    allow_collections: tuple[str, ...] = ()
    max_results: int = 8
    max_chars_per_hit: int = 1200
    total_char_budget: int = 12000
    max_history_entries: int = 20
    percentage_rank_mass: float = 40.0
    default_generative_model: str = ""
    verbose: bool = False
    #: ``ignore_question_lang_detect`` of every search: the language a
    #: question is written in must not decide which chunks are searched.
    ignore_question_lang_detect: bool = True

    # --- operations ----------------------------------------------------------
    log_level: str = "INFO"
    instructions: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_token(self) -> bool:
        """Whether a static token was configured."""
        return bool(self.api_token)

    @property
    def has_credentials(self) -> bool:
        """Whether a username and a password were configured."""
        return bool(self.username and self.password)

    @property
    def credential_source(self) -> str:
        """``"token"`` or ``"username/password"`` — for the startup log."""
        if self.has_token:
            return "token"
        if self.has_credentials:
            return "username/password"
        return "none"

    @property
    def is_http(self) -> bool:
        """Whether the server publishes instead of speaking over stdio."""
        return self.transport == STREAMABLE_HTTP

    def cap_results(self, requested: int | None) -> int:
        """``max_results`` of one call, capped by ``SSE_MCP_MAX_RESULTS``."""
        if requested is None:
            return self.max_results
        return max(1, min(int(requested), self.max_results))

    def collection_allowed(self, name: str) -> bool:
        """Whether ``name`` passes ``SSE_MCP_ALLOW_COLLECTIONS``."""
        if not self.allow_collections:
            return True
        return name in self.allow_collections

    def describe(self) -> str:
        """One line for the startup log: no token, no password."""
        return (
            f"host={self.api_host} prefix={self.api_prefix} "
            f"language={self.api_language} timeout={self.api_timeout:g}s "
            f"credentials={self.credential_source} transport={self.transport} "
            f"max_results={self.max_results}"
        )


# --- environment helpers -----------------------------------------------------
def _text(env: Mapping[str, str], name: str, default: str = "") -> str:
    """Stripped text of a variable, ``default`` when it is unset or blank."""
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
    """A number inside ``[minimum, maximum]``, or an error naming the variable."""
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
    """A boolean variable, accepting ``1/0``, ``true/false``, ``yes/no``, on/off."""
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
    """A comma-separated list, deduplicated, blanks dropped, order kept."""
    names: list[str] = []
    for entry in str(value or "").split(","):
        name = entry.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def load_config(environ: Mapping[str, str] | None = None) -> MCPConfig:
    """Read and validate the configuration.

    ``environ`` defaults to :data:`os.environ`; tests pass a mapping.  Raises
    :class:`MCPConfigError` with the offending variable named.  Missing
    credentials are fatal for the HTTP transport (a published server nobody can
    authenticate against is worse than a crash) and a warning for stdio, where
    the first tool call reports the 401 instead.
    """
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

    http_host = _text(env, "SSE_MCP_HTTP_HOST", "127.0.0.1")
    if not http_host:
        raise MCPConfigError("SSE_MCP_HTTP_HOST cannot be empty")
    http_port = int(
        _number(
            env, "SSE_MCP_HTTP_PORT", 8272.0, minimum=1, maximum=65535, whole=True
        )
    )
    http_path = "/" + _text(env, "SSE_MCP_HTTP_PATH", "/mcp").strip("/")

    api_token = _text(env, "SSE_API_TOKEN")
    username = _text(env, "SSE_MCP_USERNAME")
    password = _text(env, "SSE_MCP_PASSWORD")
    if not api_token and not (username and password):
        message = (
            "no credentials: set SSE_API_TOKEN, or both SSE_MCP_USERNAME and "
            "SSE_MCP_PASSWORD"
        )
        if transport == STREAMABLE_HTTP:
            raise MCPConfigError(f"SSE_MCP_TRANSPORT=http and {message}")
        warnings.append(f"{message} — the first tool call will answer 401")

    log_level = _text(env, "SSE_MCP_LOG_LEVEL", "INFO").upper()
    if log_level not in LOG_LEVELS:
        raise MCPConfigError(
            f"SSE_MCP_LOG_LEVEL has to be one of {list(LOG_LEVELS)}, "
            f"got {log_level!r}"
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
        username=username,
        password=password,
        default_collection=_text(env, "SSE_MCP_DEFAULT_COLLECTION"),
        allow_collections=_csv(_text(env, "SSE_MCP_ALLOW_COLLECTIONS")),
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
                minimum=0,
                maximum=100000,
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
            env, "SSE_MCP_IGNORE_QUESTION_LANG_DETECT", True
        ),
        log_level=log_level,
        instructions=_text(env, "SSE_MCP_INSTRUCTIONS"),
        warnings=tuple(warnings),
    )
