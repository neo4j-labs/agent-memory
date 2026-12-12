"""Export the documentation's sample graph as one Cypher statement.

The sample graph is what the running example (`modules/ROOT/examples/trip-planning/
trip_planning.py`) stores, written by the real library on embedded Relate. The live
Cypher blocks of the site seed an in-memory database in the reader's browser with the
statement this script writes, and the build records each block's result from it.

    uv run --project .. python tools/export_sample_graph.py build/generated/sample-graph.cypher

The Python engine (relate-db) and the browser engine (@relate/relate-wasm) are separate
releases, so the graph moves between them as Cypher text, not as a store file.

The export is reproducible: two runs write the same bytes. Every time the library records
comes from the clock given to `Memory` (its `clock=` argument), which starts at `CLOCK` and
moves on one second each time it is read, so the times follow the order of the writes (the
second budget fact is said after the first); and every random id the library generated (a version-4 UUID) is replaced, wherever it appears, by a stable one
derived from the order in which it is first met, nodes in creation order and then
relationships. Ids the library derives from content (entities, their relationships) are
kept as they are.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
import tempfile
import uuid
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore

EXAMPLE = Path(__file__).resolve().parents[1] / "modules" / "ROOT" / "examples" / "trip-planning" / "trip_planning.py"
# The first time the library itself records (createdAt, saidAt, ...); each later one is a second on.
CLOCK = datetime(2026, 4, 9, 12, 0, tzinfo=timezone.utc)
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RANDOM_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}|\b[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\b")
_STABLE = uuid.UUID("0a6e4c55-7d1b-4f0e-9a9c-5d6f3b2e1c00")


def stable_ids(rows: list[dict]) -> dict[str, str]:
    """Each random id met in the rows' property values, in order, to a stable id."""
    mapping: dict[str, str] = {}

    def visit(value) -> None:
        if isinstance(value, str):
            for found in _RANDOM_ID.findall(value):
                stable = uuid.uuid5(_STABLE, f"sample-graph/{len(mapping)}")
                mapping.setdefault(found, stable.hex if len(found) == 32 else str(stable))
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for row in rows:
        for key in sorted(row["props"]):
            visit(row["props"][key])
    return mapping


def _replace(value, mapping: dict[str, str]):
    if isinstance(value, str):
        return _RANDOM_ID.sub(lambda m: mapping[m.group(0)], value)
    if isinstance(value, list):
        return [_replace(item, mapping) for item in value]
    return value


def _example():
    spec = importlib.util.spec_from_file_location("trip_planning", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _name(name: str) -> str:
    return name if _NAME.match(name) else "`" + name.replace("`", "``") + "`"


def literal(value) -> str:
    """A Cypher literal for a property value as relate-db returns it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return f"localdatetime('{value.isoformat()}')"
        return f"datetime('{value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')}')"
    if isinstance(value, date):
        return f"date('{value.isoformat()}')"
    if isinstance(value, time):
        return f"time('{value.isoformat()}')"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(literal(item) for item in value) + "]"
    raise TypeError(f"no Cypher literal for {type(value).__name__}: {value!r}")


def _props(props: dict) -> str:
    items = [f"{_name(key)}: {literal(value)}" for key, value in sorted(props.items()) if value is not None]
    return " {" + ", ".join(items) + "}" if items else ""


async def export(out: Path) -> dict[str, int]:
    example = _example()
    with tempfile.TemporaryDirectory() as tmp:
        store = await RelateStore.open(Path(tmp) / "memory.rl")
        ticks = iter(range(10**9))
        memory = Memory(store, clock=lambda: CLOCK + timedelta(seconds=next(ticks)))
        await memory.setup()
        await example.build(memory)
        nodes = await store.read("MATCH (n) RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props ORDER BY id", {})
        rels = await store.read(
            "MATCH (a)-[r]->(b) RETURN id(a) AS a, type(r) AS type, properties(r) AS props, id(b) AS b ORDER BY id(r)", {}
        )
        await memory.close()

    mapping = stable_ids([*nodes, *rels])
    for row in [*nodes, *rels]:
        row["props"] = {key: _replace(value, mapping) for key, value in row["props"].items()}
    lines = [f"// The sample graph of the neo4j-agent-memory documentation: {len(nodes)} nodes, {len(rels)} relationships.",
             "// Written by docs/tools/export_sample_graph.py from the trip-planning example. Do not edit.",
             "CREATE"]
    parts = []
    for node in nodes:
        labels = "".join(":" + _name(label) for label in node["labels"])
        parts.append(f"  (n{node['id']}{labels}{_props(node['props'])})")
    for rel in rels:
        parts.append(f"  (n{rel['a']})-[:{_name(rel['type'])}{_props(rel['props'])}]->(n{rel['b']})")
    lines.append(",\n".join(parts))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + ";\n", encoding="utf-8")
    return {"nodes": len(nodes), "relationships": len(rels)}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: export_sample_graph.py OUT.cypher", file=sys.stderr)
        return 2
    counts = asyncio.run(export(Path(argv[1])))
    print(f"sample graph: {counts['nodes']} nodes, {counts['relationships']} relationships -> {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
