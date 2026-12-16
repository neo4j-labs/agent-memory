"""Validate the ADR Markdown without opening a database."""

import re
import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

NOTES = Path(__file__).resolve().parents[1] / "docs/adr/ADR"


def check_decision(path: Path, fields: dict, body: str) -> None:
    if fields["status"] == "proposed":
        assert not fields.keys() & {"decided", "decided_by"}, f"{path}: decision fields on a proposal"
        return

    decided = fields.get("decided")
    assert isinstance(decided, str), f"{path}: missing or unquoted decided"
    if decided != "not recorded":
        try:
            assert date.fromisoformat(decided).isoformat() == decided, f"{path}: expected YYYY-MM-DD"
        except ValueError as error:
            raise AssertionError(f"{path}: invalid decided date {decided!r}") from error
    assert fields.get("decided_by") in {"maintainer", "not recorded"}, f"{path}: invalid decided_by"

    reason = re.search(r"^## Reason[ \t]*\n(.*?)(?=^#|\Z)", body, re.M | re.S)
    assert reason and re.search(r"\w", re.sub(r"<!--.*?-->", "", reason[1], flags=re.S)), (
        f"{path}: missing or empty ## Reason"
    )


def check_vault(directory: Path) -> None:
    statuses = {}
    effective, pending = set(), set()
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{path}: missing frontmatter"
        header, body = text[4:].split("\n---\n", 1)
        fields = yaml.safe_load(header)
        name, status = fields["name"], fields["status"]
        assert name not in statuses, f"{path}: duplicate ID {name}"
        assert name == path.stem and re.fullmatch(r"[0-9]{4}", name), f"{path}: invalid name {name}"
        assert fields["type"] == "ADR", f"{path}: invalid type"
        assert status in {"proposed", "accepted", "superseded", "rejected"}, f"{path}: invalid status"
        assert fields["availability"] in {"implemented", "planned", "historical"}, f"{path}: invalid availability"
        statuses[name] = status
        check_decision(path, fields, body)

        for target in re.findall(r"\[\[ADR/([^\]]*)\]\]", text):
            assert re.fullmatch(r"[0-9]{4}", target) and (directory / f"{target}.md").is_file(), (
                f"{path}: broken wiki link to {target}"
            )
        for link in re.findall(r"\]\(([^)\s#]+\.md)(?:#[^)]*)?\)", body):
            target = Path(link)
            if "://" not in link and (target.stem.isdigit() or "ADR" in target.parts or "/" not in link):
                resolved = (directory / link).resolve()
                assert resolved.parent == directory.resolve() and resolved.is_file(), (
                    f"{path}: broken relative ADR link to {link}"
                )

        for link in fields.get("SUPERSEDES", []):
            match = re.fullmatch(r"\[\[ADR/([0-9]{4})\]\]", link)
            assert match, f"{path}: invalid SUPERSEDES link {link}"
            if status in {"accepted", "superseded"}:
                effective.add(match[1])
            else:
                pending.add((name, match[1]))

    assert statuses, "empty vault"
    for target in effective:
        assert statuses[target] == "superseded", f"{target}: accepted replacement requires superseded"
    for source, target in pending:
        if target not in effective:
            assert statuses[target] != "superseded", f"{target}: replacement {source} has not been accepted"


def test_adr_vault():
    check_vault(NOTES)


DECISION = """---
type: ADR
name: "0000"
title: "Example"
status: accepted
decided: "2026-12-13"
decided_by: maintainer
area: storage
availability: planned
REFINES:
  - "[[ADR/0001]]"
---

## Decision

Refine [ADR 0001](0001.md).

## Reason

No reason recorded.

## Evidence

See the maintainer's ruling.
"""


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("[[ADR/0001]]", "[[ADR/9999]]", "broken wiki link"),
        ("(0001.md)", "(../ADR/9999.md#decision)", "broken relative ADR link"),
        ("type: ADR", "type: Decision", "invalid type"),
        ('name: "0000"', 'name: "000"', "invalid name"),
        ("availability: planned", "availability: unknown", "invalid availability"),
        ("status: accepted", "status: unknown", "invalid status"),
        ("status: accepted", "status: proposed", "decision fields on a proposal"),
        ('decided: "2026-12-13"', "", "missing or unquoted decided"),
        ('"2026-12-13"', "2026-12-13", "missing or unquoted decided"),
        ("2026-12-13", "2026-02-29", "invalid decided date"),
        ("decided_by: maintainer", "", "invalid decided_by"),
        ("decided_by: maintainer", "decided_by: agent", "invalid decided_by"),
        ("## Reason", "## Context", "empty ## Reason"),
        ("No reason recorded.", "   ", "empty ## Reason"),
        ("No reason recorded.", "<!-- TODO -->", "empty ## Reason"),
        ("REFINES:", "SUPERSEDES:", "accepted replacement requires superseded"),
    ],
)
def test_invalid_note(tmp_path, original, replacement, error):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    (notes / "0000.md").write_text(DECISION.replace(original, replacement), encoding="utf-8")
    with pytest.raises(AssertionError, match=error):
        check_vault(notes)


@pytest.mark.parametrize("name", ["0001", "0005", "0078"])  # accepted, superseded, rejected
@pytest.mark.parametrize(
    ("remove", "error"),
    [
        (r"^decided: .+$", "missing or unquoted decided"),
        (r"^decided_by: .+$", "invalid decided_by"),
        (r"^## Reason$", "empty ## Reason"),
        (r"^decided.*$|^## Reason$", "missing or unquoted decided"),
    ],
)
def test_historical_note_requires_decision(tmp_path, name, remove, error):
    note = (NOTES / f"{name}.md").read_text(encoding="utf-8")
    (tmp_path / f"{name}.md").write_text(re.sub(remove, "", note, flags=re.M), encoding="utf-8")
    with pytest.raises(AssertionError, match=error):
        check_vault(tmp_path)


@pytest.mark.parametrize("key", ["decided", "decided_by"])
def test_proposal_rejects_either_decision_field(key):
    with pytest.raises(AssertionError, match="decision fields on a proposal"):
        check_decision(Path("0000.md"), {"status": "proposed", key: "not recorded"}, "")


def test_duplicate_id(tmp_path):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    shutil.copyfile(notes / "0001.md", notes / "9999.md")
    with pytest.raises(AssertionError, match="duplicate ID 0001"):
        check_vault(notes)


def test_proposal_does_not_supersede(tmp_path):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    proposal = DECISION.replace("REFINES:", "SUPERSEDES:").replace(
        'status: accepted\ndecided: "2026-12-13"\ndecided_by: maintainer', "status: proposed"
    )
    (notes / "0000.md").write_text(proposal.split("## Reason")[0], encoding="utf-8")
    check_vault(notes)
    previous = notes / "0001.md"
    text = previous.read_text(encoding="utf-8")
    previous.write_text(text.replace("status: accepted", "status: superseded"), encoding="utf-8")
    with pytest.raises(AssertionError, match="replacement 0000 has not been accepted"):
        check_vault(notes)
