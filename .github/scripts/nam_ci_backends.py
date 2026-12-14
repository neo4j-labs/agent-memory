"""A pytest plugin for CI: records which backend each collected test belongs to, so that
check_junit.py can tell a Relate test from a Neo4j test (run_suite.sh loads it with
`-p nam_ci_backends`). With `--nam-ci-shard MODE INDEX COUNT MANIFEST` it also selects
this job's files and records the full collection and selection for the aggregate check.

It writes JSON to the file NAM_CI_BACKENDS_FILE names, mapping each test's JUnit id
(`classname::name`, as pytest's JUnit report writes it) to one of

- "neo4j": a parameter of the test names Neo4j (`[neo4j]`, `[relate-to-neo4j]`), or the
  test requests a fixture whose name contains `neo4j` (such as `neo4j_store`);
- "relate": a parameter names Relate and none names Neo4j (`[relate]`, `[relate-True]`);
- "neutral": anything else.
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
from typing import Any

import pytest

from library_shards import assign

try:
    from _pytest.junitxml import mangle_test_address
except ImportError:  # pragma: no cover - the same rule as pytest's, should it move
    def mangle_test_address(address: str) -> list[str]:
        path, possible_open_bracket, params = address.partition("[")
        names = path.split("::")
        names[0] = names[0].replace("/", ".")
        names[0] = names[0][:-3] if names[0].endswith(".py") else names[0]
        names[-1] += possible_open_bracket + params
        return names


def _text(value: Any) -> str:
    if isinstance(value, (list, tuple, set, frozenset)):
        return " ".join(_text(v) for v in value)
    return value if isinstance(value, str) else ""


def backend(item: Any) -> str:
    callspec = getattr(item, "callspec", None)
    named = ""
    if callspec is not None:
        named = (callspec.id + " " + " ".join(_text(v) for v in callspec.params.values())).lower()
    if "neo4j" in named:
        return "neo4j"
    if "relate" in named:
        return "relate"
    if any("neo4j" in name.lower() for name in getattr(item, "fixturenames", ())):
        return "neo4j"
    return "neutral"


def junit_id(item: pytest.Item) -> str:
    names = mangle_test_address(item.nodeid)
    return "::".join([".".join(names[:-1]), names[-1]])


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--nam-ci-shard", nargs=4, metavar=("MODE", "INDEX", "COUNT", "MANIFEST"),
        help="Select one library shard and write its test manifest.",
    )


def select_shard(config: pytest.Config, items: list[pytest.Item], shard: list[str]) -> None:
    mode, raw_index, raw_count, manifest_path = shard
    if mode not in ("relate", "neo4j"):
        raise pytest.UsageError("--nam-ci-shard MODE must be relate or neo4j")
    if not re.fullmatch(r"[1-9][0-9]*", raw_index) or not re.fullmatch(r"[1-9][0-9]*", raw_count):
        raise pytest.UsageError("--nam-ci-shard INDEX and COUNT must both be positive integers")
    index, count = int(raw_index), int(raw_count)
    if index > count:
        raise pytest.UsageError("--nam-ci-shard INDEX cannot exceed COUNT")

    weights = json.loads(Path(__file__).with_name("library_timings.json").read_text(encoding="utf-8"))
    files = [item.nodeid.partition("::")[0] for item in items]
    if count > len(set(files)):
        raise pytest.UsageError("--nam-ci-shard COUNT cannot exceed the number of collected test files")
    assignment = assign(Counter(files), weights[mode]["file_seconds"], count)
    selected, deselected = [], []
    for item, file in zip(items, files, strict=True):
        (selected if assignment[file] == index else deselected).append(item)
    manifest = {
        "mode": mode, "index": index, "count": count,
        "collected": [junit_id(item) for item in items],
        "selected": [junit_id(item) for item in selected],
    }
    Path(manifest_path).write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if (shard := config.getoption("--nam-ci-shard")) is not None:
        select_shard(config, items, shard)
    path = os.environ.get("NAM_CI_BACKENDS_FILE")
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({junit_id(item): backend(item) for item in items}, handle, indent=0, sort_keys=True)
