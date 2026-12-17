"""The analytics, model-call and snapshot modules stay off the heavy import path.

A fresh interpreter, because this test process has already imported `neo4j`."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.resources import files

SCRIPT = r"""
import asyncio, json, os, sys, tempfile

from neo4j_agent_memory import analytics, model_calls, snapshot
from neo4j_agent_memory.stores import RelateStore


async def main():
    folder = tempfile.mkdtemp()
    store = await RelateStore.open(os.path.join(folder, "s.rl"))
    try:
        await store.write("CREATE (:Statement:Fact {id: 's1', userId: 'u'})-[:ABOUT]->(:Entity {id: 'e1', userId: 'u'})", {})
        found = await analytics.GdsAnalytics.detect(store)
        assert not found.available
    finally:
        await store.close()
    calls = model_calls.ModelCaller(model_calls.FileCache(os.path.join(folder, "cache")))
    await snapshot.snapshot_relate(os.path.join(folder, "s.rl"), os.path.join(folder, "snap.rl"))


asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience", "pandas", "pyarrow", "numpy", "scipy")
loaded = sorted({m.split(".")[0] for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy)})
print(json.dumps({"loaded": loaded}))
"""


def test_the_lightweight_modules_import_none_of_the_heavy_packages():
    result = subprocess.run([sys.executable, "-I", "-c", SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["loaded"] == []


def test_package_ships_empty_typing_marker():
    assert files("neo4j_agent_memory").joinpath("py.typed").read_bytes() == b""


def test_version_is_lazy_and_imports_no_engine_or_transport():
    script = """
import sys
import neo4j_agent_memory as package

assert "__version__" not in vars(package)
assert "neo4j_agent_memory.remote" not in sys.modules
installed = package.__version__
from neo4j_agent_memory import __version__
from neo4j_agent_memory.remote import LIBRARY_VERSION
from importlib.metadata import version

assert installed == __version__ == LIBRARY_VERSION == version("neo4j-agent-memory")
heavy = {"neo4j", "relate", "neo4j_graphrag", "graphdatascience", "pandas", "pyarrow", "numpy", "scipy",
         "httpx", "starlette", "uvicorn", "neo4j_agent_memory.nams", "neo4j_agent_memory.reference_server"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", script], check=True, timeout=60)
