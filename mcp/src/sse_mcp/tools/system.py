"""
tools/system.py
---------------

One question about the server itself: who is this, and what can it see.

``whoami`` is the fastest debugging aid a shared deployment has — it says
which account the token belongs to, whether the API answers, and which
collections that account is allowed to search, which is where "the collection
is missing" almost always ends up.
"""

from __future__ import annotations

import logging

from ..client import ConnectionLike
from ..config import MCPConfig
from ..projection import ToolResult
from .spec import ToolSpec

logger = logging.getLogger("sse_mcp")


def build(config: MCPConfig, connection: ConnectionLike) -> list[ToolSpec]:
    """The reads about the server and the account."""

    def whoami() -> ToolResult:
        """Account, deployment and the collections it can search."""
        info = connection.describe_user()
        try:
            info["health"] = connection.call("healthz", connection.health)
        except Exception as exc:  # noqa: BLE001 - a down API is still an answer
            logger.debug("healthz failed", exc_info=True)
            info["health"] = None
            info["health_error"] = str(exc)
        if config.allow_collections:
            info["allow_collections"] = list(config.allow_collections)
        lines = [
            f"Account: {info.get('display_name') or info.get('username') or '?'}"
            + (f" <{info['email']}>" if info.get("email") else "")
        ]
        lines.append(
            f"API: {info['api_host']}/{info['api_prefix']} "
            f"(language {info['language']}, credentials: "
            f"{info['credential_source']})"
        )
        lines.append(
            f"Visible collections: {info['visible_collection_count']}"
            + (
                f" — {', '.join(info['visible_collections'])}"
                if info["visible_collections"]
                else ""
            )
        )
        lines.append(
            "Health: "
            + (
                "ok"
                if info.get("health")
                else f"not answered ({info.get('health_error')})"
            )
        )
        return ToolResult(text="\n".join(lines), payload=info)

    return [
        ToolSpec(
            name="whoami",
            title="Who am I",
            description=(
                "The account this server calls the API as, whether the API "
                "answers, and the collections that account can search. Call it "
                "first when a collection is missing from `list_collections`, "
                "or when every call answers 401."
            ),
            fn=whoami,
        ),
    ]
