"""Run the guide's four read-only commands against the tracked Markdown vault."""

import json
import re
import shlex
import subprocess
from pathlib import Path

VAULT = Path("docs/adr")
PREFIX = "relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl".split()


def query(command: str) -> list[dict]:
    args = shlex.split(command.replace("\\\n", ""))
    assert args[: len(PREFIX)] == PREFIX, command
    output = subprocess.check_output(args, text=True)
    return [json.loads(line) for line in output.splitlines()]


def main() -> None:
    guide = (VAULT / "README.md").read_text(encoding="utf-8")
    examples = guide.split("```bash\n", 1)[1].split("```", 1)[0].strip().split("\n\n")
    note, inbound, planned, missing = map(query, examples)

    notes = {p.stem: p.read_text(encoding="utf-8") for p in (VAULT / "ADR").glob("*.md")}
    assert len(note) == 1 and note[0]["a.body"].startswith("# ADR 0236 "), "missing ADR 0236"
    assert inbound, "no links to ADR 0236"
    for row in inbound:
        source = notes[row["a.name"]]
        assert "[[ADR/0236]]" in source and row["type(r)"] + ":" in source, row
    assert planned, "no planned ADRs"
    for row in planned:
        assert "\navailability: planned\n" in notes[row["a.name"]], row

    expected = {
        name for name, text in notes.items()
        if "\nstatus: proposed\n" not in text and not re.search(r"^## Reason[ \t]*\n\s*[^#\s]", text, re.M)
    }
    actual = {row["a.name"] for row in missing}
    assert actual == expected, f"Missing-reason query disagrees with Markdown for {actual ^ expected}"
    print(f"ADR 0236, {len(inbound)} incoming links, {len(planned)} planned, {len(missing)} missing reasons")


if __name__ == "__main__":
    main()
