"""No wording left over from the project's development history: names of internal documents,
work items, review rounds, issue trackers or the people who decided things. Decision-record
numbers stay; they point at the project's decision records. Recordings under `tests/fixtures/`
are data and are not edited."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]

# Built from fragments so this file's own text does not hold the wording it refuses.
PATTERN = re.compile("|".join((
    r"docs/" r"candidates",
    r"[Cc]andidates? " r"[0-9]",
    r"queue " r"row",
    r"[Pp]hase[ -]" r"[0-9]",
    r"[Ww]ave " r"[0-9]",
    r"[Tt]rack [A-Z]" r"\b",
    r"(the|by the) owner" r"[^a-z ]{1,3}s",
    r"by the " r"owner",
    r"the owner " r"narrowed",
    r"walk" r"through",
    r"rat" r"chet",
    r"B" r"EAM",
    r"[Bb]ench" r"mark",
    r"[Ss]pike",
    r"PLAN" r"\.md",
    r"bench" r"/",
    r"stel" r"lar",
    r"[Pp]ull request " r"[0-9]",
    r"PR " r"[0-9]",
    r"[Ii]ssue " r"[0-9]+",
    r"\brow ?" r"[0-9]+",
    r"hardening-" r"20",
)))

# The lines the guard word lists themselves hold, and the one test value and one retained
# compatibility text that name what they check. Each value marks the allowed lines of its file.
EXCEPTIONS = {
    "tests/test_guidance_marks.py": ("FORBIDDEN =",),
    "tests/test_context.py": ("names_no_", "for word in ("),
    "tests/test_learn_judged.py": ("for word in (",),
    "tests/test_memory.py": ("'s sec" + "ret",),
    "src/neo4j_agent_memory/write/communities.py": ("accepts the schema as it is",),
}


def _history_failures(root: Path) -> list[str]:
    failures = []
    for folder in (root / "tests", root / "src", root / "integrations", root / "conformance",
                   root / ".github" / "scripts"):
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or {"fixtures", "__pycache__", ".venv"}.intersection(path.parts):
                continue
            allowed = EXCEPTIONS.get(path.relative_to(root).as_posix(), ())
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if PATTERN.search(line) and not any(mark in line for mark in allowed):
                    failures.append(f"{path.relative_to(root)}:{number}: {line.strip()}")
    return failures


def test_no_internal_history_wording():
    assert _history_failures(ROOT) == []


def test_integration_venv_files_are_not_read(tmp_path):
    binary = tmp_path / "integrations" / "langchain" / ".venv" / "bin" / "binary.py"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\xff\xfe\x00")
    assert _history_failures(tmp_path) == []
