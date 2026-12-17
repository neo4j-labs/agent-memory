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
PYTHON
