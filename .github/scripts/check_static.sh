#!/usr/bin/env bash
# Use the same package and optional imports for local and CI type checking.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
uv sync --locked --all-extras
uv run --no-sync mypy
uv run --no-sync ruff check src/ tests/

# Only inspect the wheel from this build, even if dist/ contains older releases.
uv run --no-sync python - <<'PYTHON'
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

with TemporaryDirectory() as out:
    subprocess.run(["uv", "build", "--wheel", "--out-dir", out], check=True)
    wheel, = Path(out).glob("*.whl")
    marker = "neo4j_agent_memory/py.typed"
    with ZipFile(wheel) as archive:
        if archive.read(marker) != b"":
            raise SystemExit(f"{marker} must be empty")
    print(f"{wheel.name} includes an empty {marker}")

    # Use the locked dependencies, but skip site initialization so the editable
    # checkout's .pth file cannot supply modules missing from the wheel.
    target = Path(out) / "installed"
    subprocess.run(["uv", "pip", "install", "--no-deps", "--target", target, wheel], check=True)
    probe = """
import sys
from pathlib import Path
sys.path[:0] = sys.argv[1:]
import neo4j_agent_memory
assert "neo4j_agent_memory.testing" not in sys.modules
from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding
assert Path(neo4j_agent_memory.testing.__file__).is_relative_to(sys.argv[1])
assert ScriptedEmbedder().dimensions == scripted_embedding().dimensions
assert ScriptedLLM().supports_structured_output
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", probe, target, sysconfig.get_path("purelib")],
                   cwd=out, check=True)
PYTHON
