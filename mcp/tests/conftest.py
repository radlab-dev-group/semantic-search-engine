"""
conftest.py
-----------

Makes ``src/sse_mcp`` importable without installing the package, so the tests
run from a plain checkout (``python -m pytest`` inside ``mcp/``).
"""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import pytest  # noqa: E402

from support import Harness, build_harness  # noqa: E402


@pytest.fixture
def harness() -> Harness:
    """A server wired to a fake session; tests fill the route table."""
    return build_harness()
