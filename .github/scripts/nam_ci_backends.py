"""A pytest plugin for CI: records which backend each collected test belongs to, so that
check_junit.py can tell a Relate test from a Neo4j test (run_suite.sh loads it with
`-p nam_ci_backends`; it changes nothing about how tests run).

It writes JSON to the file NAM_CI_BACKENDS_FILE names, mapping each test's JUnit id
(`classname::name`, as pytest's JUnit report writes it) to one of

- "neo4j": a parameter of the test names Neo4j (`[neo4j]`, `[relate-to-neo4j]`), or the
  test requests a fixture whose name contains `neo4j` (such as `neo4j_store`);
- "relate": a parameter names Relate and none names Neo4j (`[relate]`, `[relate-True]`);
- "neutral": anything else.
"""

from __future__ import annotations

import json
import os
from typing import Any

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


def pytest_collection_modifyitems(session: Any, config: Any, items: list[Any]) -> None:
    path = os.environ.get("NAM_CI_BACKENDS_FILE")
    if not path:
        return
    out = {}
    for item in items:
        names = mangle_test_address(item.nodeid)
        out["::".join([".".join(names[:-1]), names[-1]])] = backend(item)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=0, sort_keys=True)
