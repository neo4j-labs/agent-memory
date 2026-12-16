"""Run the guide's four read-only commands against the tracked Markdown vault."""

import json
import re
import shlex
import subprocess
from pathlib import Path

import yaml

VAULT = Path("docs/adr")
PREFIX = "relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl".split()


def query(command: str) -> list[dict]:
    args = shlex.split(command.replace("\\\n", ""))
    assert args[: len(PREFIX)] == PREFIX, command
    output = subprocess.check_output(args, text=True)
    return [json.loads(line) for line in output.splitlines()]


def read_vault() -> tuple[dict[str, dict], set[str]]:
    notes = {}
    missing = set()
    for path in (VAULT / "ADR").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{path}: missing frontmatter"
        header, body = text[4:].split("\n---\n", 1)
        fields = yaml.safe_load(header)
        notes[path.stem] = fields
        if fields["status"] != "proposed":
            reason = re.search(r"^## Reason[ \t]*\n(.*?)(?=^#|\Z)", body, re.M | re.S)
            if not reason or not re.search(r"\w", re.sub(r"<!--.*?-->", "", reason[1], flags=re.S)):
                missing.add(path.stem)
    return notes, missing


def main() -> None:
    guide = (VAULT / "README.md").read_text(encoding="utf-8")
    examples = guide.split("```bash\n", 1)[1].split("```", 1)[0].strip().split("\n\n")
    note, inbound, planned, missing = map(query, examples)

    notes, expected = read_vault()
    assert len(note) == 1 and note[0]["a.body"].startswith("# ADR 0236 "), "missing ADR 0236"
    assert inbound, "no links to ADR 0236"
    for row in inbound:
        links = notes[row["a.name"]].get(row["type(r)"])
        assert isinstance(links, list) and "[[ADR/0236]]" in links, row
    assert planned, "no planned ADRs"
    for row in planned:
        assert notes[row["a.name"]]["availability"] == "planned", row

    actual = {row["a.name"] for row in missing}
    assert actual == expected, f"Missing-reason query disagrees with Markdown for {actual ^ expected}"
    print(f"ADR 0236, {len(inbound)} incoming links, {len(planned)} planned, {len(missing)} missing reasons")


if __name__ == "__main__":
    main()
