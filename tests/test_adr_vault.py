"""Validate the ADR Markdown without opening a database."""

import re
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
    effective = set()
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

        for relation in ("REFINES", "DEPENDS_ON", "SUPERSEDES"):
            links = fields.get(relation, [])
            assert isinstance(links, list), f"{path}: {relation} must be a list"
            for link in links:
                match = isinstance(link, str) and re.fullmatch(r"\[\[ADR/([0-9]{4})\]\]", link)
                assert match, f"{path}: invalid {relation} link {link!r}"
                target = match[1]
                assert (directory / f"{target}.md").is_file(), f"{path}: missing {relation} target {target}"
                if relation == "SUPERSEDES" and status in {"accepted", "superseded"}:
                    effective.add(target)

        for target in re.findall(r"\[\[ADR/([^\]]*)\]\]", body):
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

    assert statuses, "empty vault"
    superseded = {name for name, status in statuses.items() if status == "superseded"}
    assert superseded == effective, "superseded IDs must match effective SUPERSEDES targets"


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
REFINES: ["[[ADR/0001]]"]
---

## Decision

Refine [ADR 0001](0001.md).

## Reason

No reason recorded.

## Evidence

See the maintainer's ruling.
"""


PREVIOUS = """---
type: ADR
name: "0001"
title: "Earlier decision"
status: accepted
decided: "not recorded"
decided_by: not recorded
area: storage
availability: historical
---

## Reason

No reason recorded.
"""

REPLACEMENT = DECISION.replace("REFINES:", "SUPERSEDES:")
SUPERSEDED = PREVIOUS.replace("status: accepted", "status: superseded")
PROPOSAL = REPLACEMENT.split("## Reason")[0].replace(
    'status: accepted\ndecided: "2026-12-13"\ndecided_by: maintainer', "status: proposed"
)


def write_vault(directory: Path, note: str = DECISION, previous: str = PREVIOUS) -> None:
    (directory / "0000.md").write_text(note, encoding="utf-8")
    (directory / "0001.md").write_text(previous, encoding="utf-8")


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("Refine", "See [[ADR/9999]] and refine", "broken wiki link"),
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
        ("REFINES:", "SUPERSEDES:", "superseded IDs must match"),
    ],
)
def test_invalid_note(tmp_path, original, replacement, error):
    write_vault(tmp_path, DECISION.replace(original, replacement))
    with pytest.raises(AssertionError, match=error):
        check_vault(tmp_path)


@pytest.mark.parametrize("relation", ["REFINES", "DEPENDS_ON", "SUPERSEDES"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ('"[[ADR/0001]]"', "must be a list"),
        ("[1234]", "invalid {relation} link"),
        ('["[[ADR:9999]]"]', "invalid {relation} link"),
        ('["[[ADR/０００１]]"]', "invalid {relation} link"),
        ('["[[ADR/9999]]"]', "missing {relation} target"),
    ],
)
def test_invalid_relationship(tmp_path, relation, value, error):
    note = DECISION.replace('REFINES: ["[[ADR/0001]]"]', f"{relation}: {value}")
    write_vault(tmp_path, note)
    with pytest.raises(AssertionError, match=error.format(relation=relation)):
        check_vault(tmp_path)


@pytest.mark.parametrize("status", ["accepted", "superseded", "rejected"])
@pytest.mark.parametrize(
    ("remove", "error"),
    [
        (r"^decided: .+$", "missing or unquoted decided"),
        (r"^decided_by: .+$", "invalid decided_by"),
        (r"^## Reason$", "empty ## Reason"),
        (r"^decided.*$|^## Reason$", "missing or unquoted decided"),
    ],
)
def test_historical_note_requires_decision(tmp_path, status, remove, error):
    previous = PREVIOUS.replace("status: accepted", f"status: {status}")
    note = REPLACEMENT if status == "superseded" else DECISION
    write_vault(tmp_path, note, re.sub(remove, "", previous, flags=re.M))
    with pytest.raises(AssertionError, match=error):
        check_vault(tmp_path)


@pytest.mark.parametrize("key", ["decided", "decided_by"])
def test_proposal_rejects_either_decision_field(tmp_path, key):
    write_vault(tmp_path, PROPOSAL.replace("status: proposed", f"status: proposed\n{key}: not recorded"))
    with pytest.raises(AssertionError, match="decision fields on a proposal"):
        check_vault(tmp_path)


def test_duplicate_id(tmp_path):
    write_vault(tmp_path, previous=DECISION)
    with pytest.raises(AssertionError, match="duplicate ID 0000"):
        check_vault(tmp_path)


@pytest.mark.parametrize(
    "note", [PROPOSAL, REPLACEMENT.replace("status: accepted", "status: rejected")], ids=["proposed", "rejected"]
)
def test_unaccepted_replacement_has_no_effect(tmp_path, note):
    write_vault(tmp_path, note)
    check_vault(tmp_path)
    write_vault(tmp_path, note, SUPERSEDED)
    with pytest.raises(AssertionError, match="superseded IDs must match"):
        check_vault(tmp_path)


def test_superseded_requires_replacement(tmp_path):
    write_vault(tmp_path, REPLACEMENT, SUPERSEDED)
    check_vault(tmp_path)
    write_vault(tmp_path, DECISION, SUPERSEDED)
    with pytest.raises(AssertionError, match="superseded IDs must match"):
        check_vault(tmp_path)


def test_supersession_chain(tmp_path):
    write_vault(tmp_path, REPLACEMENT.replace("status: accepted", "status: superseded"), SUPERSEDED)
    latest = REPLACEMENT.replace('name: "0000"', 'name: "0002"').replace("0001", "0000")
    (tmp_path / "0002.md").write_text(latest, encoding="utf-8")
    check_vault(tmp_path)
