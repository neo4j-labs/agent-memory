"""The compatibility recordings' translation table (`support/recording_compatibility.py`), checked
against the committed recordings it translates."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from neo4j_agent_memory import keys, queries as Q
from support.recording import plain
from support.recording_compatibility import RECORDING_ADDED, RECORDING_AFTER, RECORDING_BEFORE, RECORDING_CHANGED, RECORDING_STATEMENTS, RECORDING_STORE, Placed, translate
from support.recording_statements import LEGACY_RECORDING_FILES

pytestmark = pytest.mark.w0_exit

FIXTURES = Path(__file__).parent / "fixtures"
RECORDING_FILES = {**LEGACY_RECORDING_FILES, "key_scope": "key_scope_off_unchanged.json"}


def test_the_translation_tables_evidence_entries_land_where_the_recordings_hold_them():
    """The table holds the evidence writes and records ADR 0235 adds to the stages-on recordings:
    each entry is on a path the committed fixture has, on both engines, and they count as measured,
    the write batches and the stored records apart."""
    parts = {name: _parts(name) for name in {item.recording for item in RECORDING_ADDED}}
    assert Counter(a.recording for a in RECORDING_ADDED) == {"write_stages": 2}
    assert Counter(n.recording for n in RECORDING_STORE if n.adr == "0235") == {"write_stages": 10}
    assert all(cypher == Q.EVIDENCE_WRITE and params["id"].startswith("evidence:") for a in RECORDING_ADDED for cypher, params in a.call)
    for name, recordings in parts.items():
        for recording in recordings:
            translated = json.dumps(translate(name, recording))
            assert translated.count(json.dumps(Q.EVIDENCE_WRITE)) == sum(len(a.call) for a in RECORDING_ADDED if a.recording == name)
            assert translated.count('"id": "evidence:') - translated.count(json.dumps(Q.EVIDENCE_WRITE)) == \
                sum(1 for n in RECORDING_STORE if n.recording == name and n.adr == "0235")


def _parts(name: str) -> list:
    """The recording `name` as each engine's run holds it (one part for those recorded once)."""
    loaded = json.loads((FIXTURES / RECORDING_FILES[name]).read_text())
    if "RelateStore" in loaded:
        return [loaded["RelateStore"], loaded["Neo4jStore"]]
    if "relate" in loaded:
        return [loaded["relate"], loaded["neo4j"]]
    return [loaded]


def test_each_stored_change_is_held_by_every_recording_it_names_and_translated_away():
    """Each stored change replaces its exact original in every engine's recording."""
    assert Counter(c.adr for c in RECORDING_CHANGED) == {
        "0241": 1, "0250": 2, "0475": 8, "identity": 30, "spaces": 21,
    }
    for name in sorted({name for c in RECORDING_CHANGED for name in c.recordings}):
        for part in _parts(name):
            held, translated = json.dumps(part, sort_keys=True), json.dumps(translate(name, part), sort_keys=True)
            for change in (c for c in RECORDING_CHANGED if name in c.recordings):
                before, after = json.dumps(change.before, sort_keys=True), json.dumps(change.after, sort_keys=True)
                assert before in held, (name, change.before)
                assert before not in translated and after in translated
            old_alias = "UNWIND $norms AS norm MERGE (a:Alias"
            current_alias = json.dumps(Q.RESOLVE_ALIASES_WRITE)
            if name == "key_scope":
                assert old_alias not in held
                assert held.count(current_alias) == translated.count(current_alias) == 4
            else:
                assert held.count(old_alias) == translated.count(current_alias)
            assert old_alias not in translated


@pytest.mark.parametrize("name,path,count", [
    ("key_scope", ("properties/judge-on/before_forget",), 6),
    ("write_stages", ("general", "store"), 2),
])
def test_review_keys_only_change_exact_recorded_edges_and_reorder_changed_dumps(name, path, count):
    rules = [c for c in RECORDING_CHANGED if c.adr == "0475" and name in c.recordings]
    assert len(rules) == count
    for part in _parts(name):
        held, translated = json.dumps(part, sort_keys=True), json.dumps(translate(name, part), sort_keys=True)
        for rule in rules:
            row = rule.before
            item_id = keys.derived_id("same_as", row["aid"], row["bid"])
            assert rule.after == {**row, "props": {**row["props"], "itemId": item_id}}
            assert held.count(json.dumps(row, sort_keys=True)) == translated.count(json.dumps(rule.after, sort_keys=True))

    change = rules[0]
    before = change.before
    other = next(c.before for c in RECORDING_CHANGED if c.adr == "0475" and name not in c.recordings)
    unknown = {**before, "aid": "unknown"}
    keyed = {**before, "props": {**before["props"], "itemId": "existing"}}

    def relationships(rows):
        return translate(name, {"nodes": [], "relationships": rows}, at=path)["relationships"]

    untouched = plain([unknown, keyed, other])
    assert relationships(untouched) == untouched
    expected = sorted([*untouched, plain(change.after)], key=json.dumps)
    assert json.dumps(relationships([*untouched, before])) == json.dumps(expected)


def _calls(value) -> list:
    """Every recorded store call in `value`, in order, as `(tag, [cypher, ...])`."""
    if isinstance(value, dict):
        return [call for item in value.values() for call in _calls(item)]
    if isinstance(value, list):
        if value and value[0] in ("read", "write") and len(value) == 3 and isinstance(value[1], str):
            return [(value[0], [value[1]])]
        if value and value[0] == "write_batch" and len(value) == 2:
            return [("write_batch", [cypher for cypher, _ in value[1]])]
        return [call for item in value for call in _calls(item)]
    return []


def _store_calls(value):
    """Every recorded store call, with its parameters, for checking the After entries."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _store_calls(item)
    elif isinstance(value, list):
        if value and value[0] in ("read", "write") and len(value) == 3 and isinstance(value[1], str):
            yield value
        elif value and value[0] == "write_batch" and len(value) == 2:
            yield value
        else:
            for item in value:
                yield from _store_calls(item)


def test_each_trace_fulltext_read_has_a_recorded_vector_read_and_is_translated_in():
    """Each trace fulltext `After` entry matches a real recorded call and adds only its fulltext read."""
    for entry in RECORDING_AFTER:
        for name in entry.recordings:
            for part in _parts(name):
                matches = [call for call in _store_calls(part) if call[1] == entry.recorded and entry.matches(call[2])]
                assert matches, (name, entry.statement)
                translated = list(_store_calls(translate(name, part)))
                for call in matches:
                    replacement = next((r for r in RECORDING_STATEMENTS if r.old == call[1] and name in r.recordings), None)
                    vector = call if replacement is None else [
                        "read", replacement.new[0], {**replacement.rewrite(call[2]), **replacement.added},
                    ]
                    at = translated.index(vector)
                    assert translated[at + 1] == ["read", entry.statement, entry.params(call[2])]


def test_each_statement_sent_before_a_recorded_one_lands_before_each_of_them():
    """Each `RECORDING_BEFORE` entry's recorded statement is in every recording it names; after translation
    every store call that held it holds its new form (the replacement's, when a `Replacement`
    changes it too), with the entry's read as the call just before it, or the entry's statement
    just before it in its batch."""
    assert Counter((b.adr, b.placed) for b in RECORDING_BEFORE) == {
        ("flush-write-barrier", Placed.READ): 7,
        ("batched-forget", Placed.READ): sum(b.adr == "batched-forget" for b in RECORDING_BEFORE),
    }
    for name in LEGACY_RECORDING_FILES:
        for entry in (b for b in RECORDING_BEFORE if name in b.recordings):
            if (entry.first or entry.occurrence is not None or entry.when is not None or entry.unless_seen
                    or entry.statement == Q.FORGET_JOBS):
                continue  # the eight recording tests cover these context-sensitive placements
            replaced = next((r.new for r in RECORDING_STATEMENTS if r.old == entry.recorded and name in r.recordings), ())
            new = replaced[-1] if replaced else entry.recorded
            for part in _parts(name):
                recorded = sum(cypher == entry.recorded for _, cyphers in _calls(part) for cypher in cyphers)
                if not recorded and entry.adr == "batched-forget":
                    continue  # the legacy forget replacement adds the conversation-found read
                assert recorded, (name, entry.statement)
                calls = _calls(translate(name, part))
                at = [i for i, (_, cyphers) in enumerate(calls) if new in cyphers]
                assert len(at) == recorded, (name, entry.statement)
                for i in at:
                    cyphers = calls[i][1]
                    if entry.placed is Placed.READ:
                        assert calls[i - 1] == ("read", [entry.statement]) or (
                            i >= 2 and calls[i - 2] == ("read", [entry.statement])), (name, i)
                    else:
                        assert cyphers[cyphers.index(new) - 1] == entry.statement, (name, i)


def test_normalise_minted_sorts_only_store_dumps_and_preserves_parent_count():
    from support.recording_identity import normalise_minted

    def node(identifier, text):
        return {"props": {"identifier": identifier, "rev": "v", "text": text, "parentRevs": ["v1", "v2"]}}

    value = {"calls": [node("a", "Z"), node("z", "A")],
             "store": {"nodes": [node("a", "Z"), node("z", "A")], "relationships": []}}
    result = normalise_minted(value)
    assert [n["props"]["text"] for n in result["calls"]] == ["Z", "A"]
    assert [n["props"]["text"] for n in result["store"]["nodes"]] == ["A", "Z"]
    assert result["calls"][0]["props"] == {
        "identifier": "<identifier>", "rev": "<rev>", "parentRevs": ["<rev>", "<rev>"], "text": "Z",
    }
    assert value["calls"][0]["props"]["identifier"] == "a"
