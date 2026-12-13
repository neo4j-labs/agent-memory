"""Record the statements of step-through files from the example scripts their steps name.

A step-through file (a `.cypher` file under `modules/ROOT/examples/`, shown in a page with
`step-through::example$<group>/<file>.cypher[]`) is a list of steps, each started by a marker
line. A marker that names a script, beside the step file,

    // step remember.py: remember() stores the conversation and its four messages

says that the step's statements are what that script left in the store. This tool runs the
named scripts in order, as a reader following the page would (each in a fresh interpreter, on
embedded Relate, in one temporary directory), reads the store after each, and writes, under each
marker, Cypher that makes the same change: the nodes and relationships the script created, and
the properties and labels it changed on nodes that were there before. The marker lines and the
comments above the first marker are kept as written.

    uv run python docs/tools/record_steps.py            # every step file whose markers name scripts
    uv run python docs/tools/record_steps.py FILE ...   # these files
    uv run python docs/tools/record_steps.py --check    # fail if a file is not what would be written

Random ids the library generates (version-4 UUIDs) are replaced by stable ones, in the order they
are first met. Times are what the library recorded when the scripts ran; `normalise` blanks them,
and UUIDs, for comparing two recordings. A step that deletes, or changes a relationship, is not
supported yet: the tool says so and stops.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import date, datetime, time, timezone
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "modules" / "ROOT" / "examples"
MARKER = re.compile(r"^// step(?: ([A-Za-z0-9_./-]+\.py))?: (.+)$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RANDOM_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}|\b[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\b")
_STABLE = uuid.UUID("0a6e4c55-7d1b-4f0e-9a9c-5d6f3b2e1c01")
_TEMPORAL = re.compile(r"\b(datetime|localdatetime|date|time)\('[^']*'\)")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


def normalise(text: str) -> str:
    """The text with times and UUIDs blanked, for comparing two recordings."""
    return _UUID.sub("<uuid>", _TEMPORAL.sub(lambda m: f"{m.group(1)}('<time>')", text))


def _name(name: str) -> str:
    return name if _NAME.match(name) else "`" + name.replace("`", "``") + "`"


def literal(value) -> str:
    """A Cypher literal for a property value as relate returns it."""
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
    items = [f"{_name(k)}: {literal(v)}" for k, v in sorted(props.items()) if v is not None]
    return " {" + ", ".join(items) + "}" if items else ""


def parse(text: str) -> tuple[list[str], list[tuple[str, str | None]]]:
    """The lines above the first marker, and each marker line with the script it names."""
    head, markers = [], []
    for line in text.splitlines():
        match = MARKER.match(line.strip())
        if match:
            markers.append((line.strip(), match.group(1)))
        elif not markers:
            head.append(line)
    return head, markers


def snapshot(store: Path) -> dict:
    import relate

    conn = relate.connect(str(store))
    try:
        nodes = {r["id"]: (tuple(r["labels"]), dict(r["props"])) for r in (row.data() for row in conn.execute(
            "MATCH (n) RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props", {}))}
        rels = {r["id"]: (r["a"], r["type"], r["b"], dict(r["props"])) for r in (row.data() for row in conn.execute(
            "MATCH (a)-[r]->(b) RETURN id(r) AS id, id(a) AS a, type(r) AS type, id(b) AS b, properties(r) AS props", {}))}
    finally:
        conn.close()
    return {"nodes": nodes, "rels": rels}


def _stable(snapshots: list[dict]) -> None:
    """Replace every random id in the snapshots, in place, by a stable one."""
    mapping: dict[str, str] = {}

    def fix(value):
        if isinstance(value, str):
            for found in _RANDOM_ID.findall(value):
                stable = uuid.uuid5(_STABLE, f"steps/{len(mapping)}")
                mapping.setdefault(found, stable.hex if len(found) == 32 else str(stable))
            return _RANDOM_ID.sub(lambda m: mapping[m.group(0)], value)
        if isinstance(value, list):
            return [fix(item) for item in value]
        return value

    for snap in snapshots:
        for key in sorted(snap["nodes"]):
            labels, props = snap["nodes"][key]
            snap["nodes"][key] = (labels, {k: fix(props[k]) for k in sorted(props)})
        for key in sorted(snap["rels"]):
            a, t, b, props = snap["rels"][key]
            snap["rels"][key] = (a, t, b, {k: fix(props[k]) for k in sorted(props)})


def statements(before: dict, after: dict, where: str) -> str:
    """Cypher that turns the graph `before` into the graph `after`."""
    gone = [k for k in before["nodes"] if k not in after["nodes"]] + [k for k in before["rels"] if k not in after["rels"]]
    changed_rels = [k for k in before["rels"] if k in after["rels"] and before["rels"][k] != after["rels"][k]]
    if gone or changed_rels:
        raise SystemExit(f"{where}: the step deletes or changes a relationship, which record_steps.py does not support yet")
    new_nodes = [k for k in sorted(after["nodes"]) if k not in before["nodes"]]
    new_rels = [k for k in sorted(after["rels"]) if k not in before["rels"]]
    changed = [k for k in sorted(before["nodes"]) if before["nodes"][k] != after["nodes"][k]]
    used = sorted({end for k in new_rels for end in (after["rels"][k][0], after["rels"][k][2])
                   if end in before["nodes"]} | set(changed))
    lines = []
    if used:
        signatures = [before["nodes"][k] for k in before["nodes"]]
        for k in used:
            if signatures.count(before["nodes"][k]) > 1:
                raise SystemExit(f"{where}: node {k} cannot be told apart from another by its labels and properties")
        lines.append("MATCH " + ",\n      ".join(
            f"(n{k}{''.join(':' + _name(label) for label in before['nodes'][k][0])}{_props(before['nodes'][k][1])})" for k in used))
    created = [f"(n{k}{''.join(':' + _name(label) for label in after['nodes'][k][0])}{_props(after['nodes'][k][1])})"
               for k in new_nodes]
    created += [f"(n{a})-[:{_name(t)}{_props(p)}]->(n{b})" for a, t, b, p in (after["rels"][k] for k in new_rels)]
    if created:
        lines.append("CREATE " + ",\n       ".join(created))
    for k in changed:
        (old_labels, old), (new_labels, new) = before["nodes"][k], after["nodes"][k]
        for label in new_labels:
            if label not in old_labels:
                lines.append(f"SET n{k}:{_name(label)}")
        for label in old_labels:
            if label not in new_labels:
                lines.append(f"REMOVE n{k}:{_name(label)}")
        for prop in sorted(new):
            if old.get(prop) != new[prop]:
                lines.append(f"SET n{k}.{_name(prop)} = {literal(new[prop])}")
        for prop in sorted(old):
            if prop not in new:
                lines.append(f"REMOVE n{k}.{_name(prop)}")
    return "\n".join(lines) + (";" if lines else "")


def render(path: Path) -> str:
    """The step file at `path` with each step's statements recorded from its script."""
    path = path.resolve()  # the scripts run in a temporary directory: name them by absolute path
    head, markers = parse(path.read_text(encoding="utf-8"))
    if not markers or any(script is None for _, script in markers):
        raise SystemExit(f"{path}: every step must name a script to be recorded")
    snapshots = []
    with tempfile.TemporaryDirectory() as tmp:
        for _, script in markers:
            done = subprocess.run([sys.executable, str(path.parent / script)], cwd=tmp,
                                  capture_output=True, text=True, timeout=300)
            if done.returncode != 0:
                raise SystemExit(f"{path}: {script} failed:\n{done.stdout}\n{done.stderr}")
            stores = sorted(Path(tmp).glob("*.rl"))
            if len(stores) != 1:
                raise SystemExit(f"{path}: after {script}, expected one Relate store (*.rl) in the directory, found {len(stores)}")
            snapshots.append(snapshot(stores[0]))
    _stable(snapshots)
    out = [*head]
    previous = {"nodes": {}, "rels": {}}
    for (line, script), snap in zip(markers, snapshots):
        out.append(line)
        body = statements(previous, snap, f"{path.name}, {script}")
        if body:
            out.append(body)
        previous = snap
    return "\n".join(out).rstrip() + "\n"


def recorded_files() -> list[Path]:
    """Every step file under the examples whose markers name scripts."""
    found = []
    for path in sorted(EXAMPLES.rglob("*.cypher")):
        _, markers = parse(path.read_text(encoding="utf-8"))
        if markers and all(script for _, script in markers):
            found.append(path)
    return found


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files = [Path(a) for a in argv if a != "--check"] or recorded_files()
    stale = []
    for path in files:
        text = render(path)
        if check:
            if normalise(text) != normalise(path.read_text(encoding="utf-8")):
                stale.append(path)
        else:
            path.write_text(text, encoding="utf-8")
            print("recorded", path.relative_to(EXAMPLES) if path.is_relative_to(EXAMPLES) else path)
    if stale:
        print("not what the scripts write now:", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
