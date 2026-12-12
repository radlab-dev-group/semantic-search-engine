"""
test_config.py
--------------

The environment is the whole configuration surface, so it is where a
misdeployment shows up first: every rule of :mod:`sse_mcp.config` gets a case.
"""

from __future__ import annotations

import pytest

from sse_mcp.config import (
    MCPConfigError,
    STDIO,
    STREAMABLE_HTTP,
    load_config,
)

HOST = "http://sse.test:8271"


def env(**values: str) -> dict[str, str]:
    """An environment with a reachable host, plus the values under test."""
    return {"SSE_API_HOST": HOST, **values}


def test_defaults() -> None:
    config = load_config(env(SSE_API_TOKEN="t"))
    assert config.api_prefix == "api"
    assert config.api_language == "pl"
    assert config.api_timeout == 60.0
    assert config.transport == STDIO
    assert config.http_port == 8272
    assert config.http_path == "/mcp"
    assert config.max_results == 8
    assert config.max_chars_per_hit == 1200
    assert config.total_char_budget == 12000
    assert config.percentage_rank_mass == 40.0
    assert config.log_level == "INFO"
    assert config.ignore_question_lang_detect is False
    assert config.warnings == ()


def test_legacy_engines_can_ignore_question_language_explicitly() -> None:
    config = load_config(
        env(SSE_MCP_IGNORE_QUESTION_LANG_DETECT="true", SSE_API_TOKEN="t")
    )
    assert config.ignore_question_lang_detect is True


def test_host_is_required() -> None:
    with pytest.raises(MCPConfigError) as caught:
        load_config({"SSE_API_TOKEN": "t"})
    assert "SSE_API_HOST" in str(caught.value)


def test_prefix_loses_its_trailing_slash() -> None:
    config = load_config(env(SSE_API_PREFIX="api/v1/", SSE_API_TOKEN="t"))
    assert config.api_prefix == "api/v1"


def test_language_is_trimmed_and_lowercased() -> None:
    config = load_config(env(SSE_API_LANGUAGE=" PL ", SSE_API_TOKEN="t"))
    assert config.api_language == "pl"


def test_a_blank_language_falls_back_to_the_default() -> None:
    config = load_config(env(SSE_API_LANGUAGE="", SSE_API_TOKEN="t"))
    assert config.api_language == "pl"


@pytest.mark.parametrize("language", ["de", "english"])
def test_language_is_checked(language: str) -> None:
    with pytest.raises(MCPConfigError) as caught:
        load_config(env(SSE_API_LANGUAGE=language, SSE_API_TOKEN="t"))
    assert "SSE_API_LANGUAGE" in str(caught.value)


@pytest.mark.parametrize(
    "name,value",
    [
        ("SSE_API_TIMEOUT", "abc"),
        ("SSE_API_TIMEOUT", "0"),
        ("SSE_MCP_MAX_RESULTS", "0"),
        ("SSE_MCP_MAX_RESULTS", "101"),
        ("SSE_MCP_HTTP_PORT", "70000"),
        ("SSE_MCP_TOTAL_CHAR_BUDGET", "10"),
        ("SSE_MCP_PERCENTAGE_RANK_MASS", "150"),
    ],
)
def test_numbers_are_parsed_and_ranged(name: str, value: str) -> None:
    with pytest.raises(MCPConfigError) as caught:
        load_config(env(**{name: value}, SSE_API_TOKEN="t"))
    assert name in str(caught.value)


def test_transport_aliases() -> None:
    credentials = {"SSE_API_TOKEN": "t"}
    assert load_config(env(**credentials)).transport == STDIO
    assert (
        load_config(env(SSE_MCP_TRANSPORT="http", **credentials)).transport
        == STREAMABLE_HTTP
    )
    assert (
        load_config(
            env(SSE_MCP_TRANSPORT="streamable-http", **credentials)
        ).transport
        == STREAMABLE_HTTP
    )


def test_unknown_transport_names_the_variable() -> None:
    with pytest.raises(MCPConfigError) as caught:
        load_config(env(SSE_MCP_TRANSPORT="grpc", SSE_API_TOKEN="t"))
    assert "SSE_MCP_TRANSPORT" in str(caught.value)


def test_http_path_gains_its_slash() -> None:
    config = load_config(
        env(SSE_MCP_TRANSPORT="http", SSE_MCP_HTTP_PATH="mcp", SSE_API_TOKEN="t")
    )
    assert config.http_path == "/mcp"


@pytest.mark.parametrize(
    "url",
    [
        "http://[::1/mcp",
        "https://:8272/mcp",
        "https://mcp.example.test:bad/mcp",
        "https://user:pass@mcp.example.test/mcp",
        "https://mcp.example.test/my mcp",
        "https://mcp.example.test/mcp?token=x",
        "ftp://mcp.example.test/mcp",
    ],
)
def test_public_url_syntax_errors_name_the_setting(url: str) -> None:
    with pytest.raises(MCPConfigError, match="SSE_MCP_PUBLIC_URL"):
        load_config(env(SSE_API_TOKEN="t", SSE_MCP_PUBLIC_URL=url))


def test_allow_collections_is_a_deduplicated_list() -> None:
    config = load_config(
        env(SSE_MCP_ALLOW_COLLECTIONS=" alpha, beta ,alpha,", SSE_API_TOKEN="t")
    )
    assert config.allow_collections == ("alpha", "beta")
    assert config.collection_allowed("beta")
    assert not config.collection_allowed("gamma")


def test_cap_results_never_exceeds_the_configuration() -> None:
    config = load_config(env(SSE_MCP_MAX_RESULTS="5", SSE_API_TOKEN="t"))
    assert config.cap_results(None) == 5
    assert config.cap_results(3) == 3
    assert config.cap_results(50) == 5
    assert config.cap_results(0) == 1


def test_flags_accept_the_usual_spellings() -> None:
    for spelling in ("1", "true", "YES", "on"):
        config = load_config(env(SSE_MCP_VERBOSE=spelling, SSE_API_TOKEN="t"))
        assert config.verbose is True
    config = load_config(env(SSE_MCP_VERBOSE="off", SSE_API_TOKEN="t"))
    assert config.verbose is False
    with pytest.raises(MCPConfigError):
        load_config(env(SSE_MCP_VERBOSE="maybe", SSE_API_TOKEN="t"))


def test_missing_credentials_warn_on_stdio() -> None:
    config = load_config(env())
    assert config.credential_source == "none"
    assert len(config.warnings) == 1
    assert "SSE_API_TOKEN" in config.warnings[0]


def test_missing_credentials_are_fatal_over_http() -> None:
    with pytest.raises(MCPConfigError) as caught:
        load_config(env(SSE_MCP_TRANSPORT="http"))
    assert "SSE_MCP_TRANSPORT=http" in str(caught.value)


def test_username_without_password_is_not_credentials() -> None:
    config = load_config(env(SSE_MCP_USERNAME="mcp"))
    assert config.has_credentials is False
    assert config.warnings


def test_username_and_password_are_credentials() -> None:
    config = load_config(env(SSE_MCP_USERNAME="mcp", SSE_MCP_PASSWORD="secret"))
    assert config.has_credentials is True
    assert config.credential_source == "username/password"
    assert config.warnings == ()


def test_describe_leaks_no_secret() -> None:
    config = load_config(
        env(
            SSE_API_TOKEN="super-secret",
            SSE_MCP_USERNAME="mcp",
            SSE_MCP_PASSWORD="another-secret",
        )
    )
    described = config.describe()
    assert "super-secret" not in described
    assert "another-secret" not in described
    assert "credentials=token" in described
