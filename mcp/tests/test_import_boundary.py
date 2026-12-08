"""
test_import_boundary.py
-----------------------

The rule which keeps the server light for a year: it talks to the backend over
HTTP through ``sse_lib`` and imports nothing heavier.  Mirrors
``src/sse_api/engine/tests/test_import_boundaries.py`` on the other side.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")

#: Modules which would mean the server grew a dependency it must not have.
FORBIDDEN = ("django", "sse_api", "sse_tools", "pymilvus", "torch", "langchain")


def test_importing_the_server_stays_light() -> None:
    probe = f"""
import sys
sys.path.insert(0, {SRC!r})
import sse_mcp.server  # noqa: F401
import sse_mcp.tools  # noqa: F401
for name in sys.modules:
    root = name.split(".")[0]
    assert root not in {FORBIDDEN!r}, root
print("ok")
"""
    finished = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )
    assert finished.returncode == 0, finished.stderr
    assert "ok" in finished.stdout


def test_the_package_never_imports_the_backend() -> None:
    """A static check, so the rule survives a machine without the packages."""
    offenders = []
    for path in sorted(Path(SRC).rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("import ", "from ")):
                continue
            root = stripped.split()[1].split(".")[0]
            if root in FORBIDDEN:
                offenders.append(f"{path.name}: {stripped}")
    assert offenders == []
