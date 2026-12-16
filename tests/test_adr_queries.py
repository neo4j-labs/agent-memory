"""Compare guide query results with a synthetic Markdown vault, without a Relate process."""

import pytest

import check_adr_queries

NOTE = """---
name: "0001"
status: accepted
availability: planned
REFINES: ["[[ADR/0236]]"]
SUPERSEDES: ["[[ADR/0002]]"]
---

## Reason

The old decision needs clarification.
"""


@pytest.fixture
def checker(tmp_path, monkeypatch):
    (tmp_path / "ADR").mkdir()
    (tmp_path / "README.md").write_text("```bash\nnote\n\ninbound\n\nplanned\n\nmissing\n```", encoding="utf-8")
    monkeypatch.setattr(check_adr_queries, "VAULT", tmp_path)

    def check(text, relation="REFINES"):
        (tmp_path / "ADR/0001.md").write_text(text, encoding="utf-8")
        results = {
            "note": [{"a.body": "# ADR 0236 Example"}],
            "inbound": [{"a.name": "0001", "type(r)": relation}],
            "planned": [{"a.name": "0001"}],
            "missing": [],
        }
        monkeypatch.setattr(check_adr_queries, "query", results.__getitem__)
        check_adr_queries.main()

    return check


def test_quoted_availability(checker):
    checker(NOTE.replace("availability: planned", 'availability: "planned"'))


def test_body_cannot_supply_planned_availability(checker):
    note = NOTE.replace("availability: planned", "availability: implemented")
    with pytest.raises(AssertionError, match="0001"):
        checker(note + "\navailability: planned\n")


def test_relationship_must_link_the_reported_target(checker):
    with pytest.raises(AssertionError, match="SUPERSEDES"):
        checker(NOTE, relation="SUPERSEDES")


def test_relationship_must_be_a_list(checker):
    with pytest.raises(AssertionError, match="REFINES"):
        checker(NOTE.replace('["[[ADR/0236]]"]', '"[[ADR/0236]]"'))


@pytest.mark.parametrize("header", ["", "scalar", "- item", "null"])
def test_header_must_be_a_mapping(checker, header):
    with pytest.raises(AssertionError, match=r"0001\.md: .*mapping"):
        checker(f"---\n{header}\n---\n")


def test_invalid_yaml_identifies_note(checker):
    with pytest.raises(AssertionError, match=r"0001\.md: invalid YAML"):
        checker("---\nname: [\n---\n")


def test_quoted_proposal_does_not_need_a_reason(checker):
    checker(NOTE.split("## Reason")[0].replace("status: accepted", 'status: "proposed"'))


def test_comment_alone_does_not_match_an_empty_missing_set(checker):
    with pytest.raises(AssertionError, match="Missing-reason query"):
        checker(NOTE.split("## Reason")[0] + "## Reason\n<!-- TODO -->\n")
