"""The compatibility recordings' translation table (`support/recording_compatibility.py`), checked
against the committed recordings it translates."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from neo4j_agent_memory import queries as Q
from support.recording_compatibility import RECORDING_ADDED, RECORDING_AFTER, RECORDING_BEFORE, RECORDING_CHANGED, RECORDING_STATEMENTS, RECORDING_STORE, Placed, translate

pytestmark = pytest.mark.w0_exit

FIXTURES = Path(__file__).parent / "fixtures"


def test_the_translation_tables_evidence_entries_land_where_the_recordings_hold_them():
    """The table holds the evidence writes and records ADR 0235 adds to the stages-on recordings:
    each entry is on a path the committed fixture has, on both engines, and they count as measured,
    the write batches and the stored records apart."""
    loaded = {"key_scope": json.loads((FIXTURES / "key_scope_off_unchanged.json").read_text())}
    parts = {name: [loaded[name]["RelateStore"], loaded[name]["Neo4jStore"]] for name in loaded}
    parts["write_stages"] = [json.loads((FIXTURES / "write_stages_unchanged.json").read_text())]
    assert Counter(a.recording for a in RECORDING_ADDED) == {"key_scope": 6, "write_stages": 2}
    assert Counter(n.recording for n in RECORDING_STORE if n.adr == "0235") == {"key_scope": 14, "write_stages": 10}
    assert Counter(n.recording for n in RECORDING_STORE if n.adr == "erasure") == {
        "default": 7, "reasoning": 1, "key_scope": 2}
    assert all(cypher == Q.EVIDENCE_WRITE and params["id"].startswith("evidence:") for a in RECORDING_ADDED for cypher, params in a.call)
    for name, recordings in parts.items():
        for recording in recordings:
            translated = json.dumps(translate(name, recording))
            assert translated.count(json.dumps(Q.EVIDENCE_WRITE)) == sum(len(a.call) for a in RECORDING_ADDED if a.recording == name)
            assert translated.count('"id": "evidence:') - translated.count(json.dumps(Q.EVIDENCE_WRITE)) == \
                sum(1 for n in RECORDING_STORE if n.recording == name and n.adr == "0235")


def _parts(name: str) -> list:
    """The recording `name` as each engine's run holds it (one part for those recorded once)."""
    files = {"default": "off_means_unchanged.json", "reasoning": "off_means_unchanged_reasoning.json",
             "key_scope": "key_scope_off_unchanged.json", "write_stages": "write_stages_unchanged.json"}
    loaded = json.loads((FIXTURES / files[name]).read_text())
    return [loaded["RelateStore"], loaded["Neo4jStore"]] if name == "key_scope" else [loaded]


def test_each_stored_change_is_held_by_every_recording_it_names_and_translated_away():
    """Each `RECORDING_CHANGED` entry's `before` is in every part of the recordings it names (schema version
    2's record in the four that dump the store; the aliases in the two that run resolve); after
    translation none is left and each `after` is there instead, and every recorded alias write is
    translated to the new statement."""
    assert Counter(c.adr for c in RECORDING_CHANGED) == {"0241": 2, "0250": 6, "identity": 62, "spaces": 61}
    for name in sorted({name for c in RECORDING_CHANGED for name in c.recordings}):
        for part in _parts(name):
            held, translated = json.dumps(part, sort_keys=True), json.dumps(translate(name, part), sort_keys=True)
            for change in (c for c in RECORDING_CHANGED if name in c.recordings):
                before, after = json.dumps(change.before, sort_keys=True), json.dumps(change.after, sort_keys=True)
                assert before in held, (name, change.before)
                assert before not in translated and after in translated
            assert held.count("UNWIND $norms AS norm MERGE (a:Alias") == translated.count(json.dumps(Q.RESOLVE_ALIASES_WRITE))
            assert "UNWIND $norms AS norm MERGE (a:Alias" not in translated


_FILES = {"default": "off_means_unchanged.json", "reasoning": "off_means_unchanged_reasoning.json",
          "key_scope": "key_scope_off_unchanged.json", "learn_judged": "learn_judged_off_unchanged.json",
          "outcome_off": "outcome_off_unchanged.json", "outcome_v1": "outcome_v1_unchanged.json",
          "traces": "traces_unchanged.json", "write_stages": "write_stages_unchanged.json"}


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
        for name in entry.recordings - {"outcome_off"}:
            loaded = json.loads((FIXTURES / _FILES[name]).read_text())
            parts = [loaded[engine] for engine in sorted(loaded)] if name not in ("default", "reasoning", "write_stages") \
                else [loaded]
            for part in parts:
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
        ("0255", Placed.READ): 3, ("0248", Placed.READ): 2, ("0248", Placed.BATCHED): 2,
        ("flush-write-barrier", Placed.READ): 8,
        ("batched-forget", Placed.READ): sum(b.adr == "batched-forget" for b in RECORDING_BEFORE),
    }
    for name, file in _FILES.items():
        if name == "outcome_off":
            continue  # this fixture now records the current statements in full
        loaded = json.loads((FIXTURES / file).read_text())
        parts = [loaded[engine] for engine in sorted(loaded)] if name not in ("default", "reasoning", "write_stages") \
            else [loaded]
        for entry in (b for b in RECORDING_BEFORE if name in b.recordings):
            if (entry.first or entry.occurrence is not None or entry.when is not None or entry.unless_seen
                    or entry.statement == Q.FORGET_JOBS):
                continue  # the eight recording tests cover these context-sensitive placements
            replaced = next((r.new for r in RECORDING_STATEMENTS if r.old == entry.recorded and name in r.recordings), ())
            new = replaced[-1] if replaced else entry.recorded
            for part in parts:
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
