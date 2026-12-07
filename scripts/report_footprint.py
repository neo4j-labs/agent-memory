"""Report the project's footprint: source size, install size and cold import times.

    uv run --extra relate python scripts/report_footprint.py

Prints the source line count of src/neo4j_agent_memory, the size of the
environment's installed packages, and the cold import time of each of:
neo4j_agent_memory, the embedded Relate path with no models, and neo4j,
neo4j_graphrag.llm and graphdatascience. Each import runs in a fresh
subprocess, repeated, and the median is reported (the first run of a
package after install is slower while bytecode is compiled, so one
unmeasured warm-up run per target comes first).
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "neo4j_agent_memory"
REPEATS = 5
# ADR 0073 dropped the 8,000-line cap: the source size is reported, never a failure.

# The embedded Relate path with no models: the package, the store, and one open
# and close of a store file. No embedder or LLM is built.
RELATE_NO_MODELS = (
    "import asyncio, os, tempfile\n"
    "from neo4j_agent_memory import Memory\n"
    "from neo4j_agent_memory.stores import RelateStore\n"
    "store = RelateStore(os.path.join(tempfile.mkdtemp(), 'f.rl'))\n"
    "asyncio.run(store.close())\n"
)

TARGETS = {
    "neo4j_agent_memory": "import neo4j_agent_memory",
    "embedded Relate, no models (import, open and close a store)": RELATE_NO_MODELS,
    "neo4j": "import neo4j",
    "neo4j_graphrag.llm": "import neo4j_graphrag.llm",
    "graphdatascience": "import graphdatascience",
}


def source_lines() -> tuple[int, int]:
    files = sorted(SOURCE.rglob("*.py"))
    return sum(len(f.read_text().splitlines()) for f in files), len(files)


def installed_size_mb() -> tuple[float, Path]:
    site = Path(sysconfig.get_paths()["purelib"])
    total = sum(f.stat().st_size for f in site.rglob("*") if f.is_file() and not f.is_symlink())
    return total / 1e6, site


def cold_import_ms(code: str) -> float | None:
    def once() -> float | None:
        start = time.perf_counter()
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        elapsed = (time.perf_counter() - start) * 1000
        if done.returncode:
            print(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "failed", file=sys.stderr)
            return None
        return elapsed

    if once() is None:
        return None
    samples = [once() for _ in range(REPEATS)]
    return None if None in samples else statistics.median(samples)  # type: ignore[arg-type]


def baseline_ms() -> float:
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-I", "-c", "pass"], check=True)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main() -> int:
    lines, count = source_lines()
    print(f"source: {lines} lines in {count} files under src/neo4j_agent_memory (reported; no cap, ADR 0073)")
    size, site = installed_size_mb()
    print(f"installed packages: {size:.0f} MB in {site}")
    empty = baseline_ms()
    print(f"cold import, fresh interpreter each, median of {REPEATS} after one warm-up; an empty interpreter takes {empty:.0f} ms:")
    status = 0
    for name, code in TARGETS.items():
        elapsed = cold_import_ms(code)
        if elapsed is None:
            print(f"  {name:<65} FAILED to import")
            status = 1
        else:
            print(f"  {name:<65} {elapsed:6.0f} ms total, {elapsed - empty:6.0f} ms over an empty interpreter")
    return status


if __name__ == "__main__":
    sys.exit(main())
