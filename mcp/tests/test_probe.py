"""Environment/URL handling of the standalone authenticated HTTP probe."""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path
from typing import Any

import pytest

PROBE: dict[str, Any] = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "probe.py")
)


@pytest.mark.parametrize(
    "bind,expected_host",
    [
        ("0.0.0.0", "127.0.0.1"),
        ("::", "127.0.0.1"),
        ("[::]", "127.0.0.1"),
        ("*", "127.0.0.1"),
        ("::1", "[::1]"),
        ("[::1]", "[::1]"),
    ],
)
def test_probe_builds_loopback_and_wildcard_urls(
    monkeypatch: pytest.MonkeyPatch, bind: str, expected_host: str
) -> None:
    for name in (
        "SSE_MCP_PUBLIC_URL",
        "SSE_MCP_HTTP_PORT",
        "SSE_MCP_HTTP_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSE_MCP_HTTP_HOST", bind)
    args = argparse.Namespace(mcp=None)
    assert PROBE["_mcp_url"](args) == f"http://{expected_host}:8272/mcp"


def test_probe_prefers_explicit_url_and_probe_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SSE_MCP_PUBLIC_URL", "https://mcp.example.test/mcp")
    args = argparse.Namespace(mcp=None)
    assert PROBE["_mcp_url"](args) == "https://mcp.example.test/mcp"
    args.mcp = "https://override.example.test/mcp"
    assert PROBE["_mcp_url"](args) == args.mcp

    monkeypatch.setenv("SSE_MCP_AUTH_TOKEN", "static-token")
    monkeypatch.setenv("SSE_API_TOKEN", "upstream-token")
    monkeypatch.setenv("SSE_MCP_PROBE_TOKEN", "probe-token")
    assert PROBE["_bearer_token"]() == "probe-token"
    monkeypatch.delenv("SSE_MCP_PROBE_TOKEN")
    assert PROBE["_bearer_token"]() == "static-token"
    monkeypatch.setenv("SSE_MCP_PASSTHROUGH_AUTH", "true")
    assert PROBE["_bearer_token"]() == "upstream-token"
