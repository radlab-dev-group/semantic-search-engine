"""
sse_mcp
-------

A read-only Model Context Protocol server for a Semantic Search Engine
deployment.  It exposes ``search``, the collection and document listings,
document text, generation over a stored search and the search history, and it
reaches the backend exclusively through :mod:`sse_lib` over HTTP.

The package is deliberately light: its runtime stack is ``mcp``, ``sse-lib``
and its Pydantic/httpx2 support, never the Django or ML stack, so it
installs quickly and runs from a laptop against a remote API.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
