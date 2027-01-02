"""Builds the wheel, installs it with the `relate` extra into a clean environment outside the
checkout, and runs the README's marked samples there. Needs `uv`; `UV_PYTHON` picks the Python.

    uv run --no-project .github/scripts/wheel_quickstart.py
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"^<!-- readme-test -->\n```python\n(.*?)\n```$", re.S | re.M)  # as in tests/test_readme_examples.py
VERSIONS = (
    "import neo4j_agent_memory as m, platform, sys; from importlib.metadata import version; "
    "print('Python', platform.python_version(), '| neo4j-agent-memory', m.__version__, "
    "'| relate-db', version('relate-db'), '|', m.__file__)"
)


def run(*command: str | Path, cwd: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")} | {"PYTHONUTF8": "1"}
    done = subprocess.run([str(c) for c in command], cwd=cwd, env=env, text=True, encoding="utf-8", stdout=subprocess.PIPE)
    print(done.stdout, end="", flush=True)
    if done.returncode:
        sys.exit(f"failed ({done.returncode}): {' '.join(map(str, command))}")
    return done.stdout


def main() -> None:
    samples = BLOCK.findall((ROOT / "README.md").read_text(encoding="utf-8"))
    if not samples:
        sys.exit("README.md has no sample marked <!-- readme-test -->")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = Path(folder).resolve()
        run("uv", "build", "--wheel", "--out-dir", work / "dist", ROOT, cwd=work)
        wheel = next((work / "dist").glob("*.whl"))
        run("uv", "venv", work / "env", cwd=work)
        python = work / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run("uv", "pip", "install", "--python", python, f"{wheel}[relate]", cwd=work)
        print(platform.platform())
        if str(ROOT) in run(python, "-c", VERSIONS, cwd=work):
            sys.exit("the package was imported from the checkout, not from the wheel")
        for number, code in enumerate(samples, 1):
            place = work / f"sample-{number}"
            place.mkdir()
            (place / "sample.py").write_text(code, encoding="utf-8")
            print(f"--- sample {number}", flush=True)
            run(python, "sample.py", cwd=place)
    print(f"{len(samples)} README sample(s) ran from the installed wheel")


if __name__ == "__main__":
    main()
