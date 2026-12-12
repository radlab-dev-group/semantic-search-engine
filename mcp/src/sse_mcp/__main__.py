"""``python -m sse_mcp`` — the stdio server of the package."""

from __future__ import annotations

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
