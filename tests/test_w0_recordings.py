"""ADR 0244's translation table (`support/w0_recordings.py`), checked against the committed
recordings it translates."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from neo4j_agent_memory import queries as Q
from support.w0_recordings import W0_ADDED, W0_BEFORE, W0_CHANGED, W0_STATEMENTS, W0_STORE, Placed, translate

FIXTURES = Path(__file__).parent / "fixtures"


def test_the_translation_tables_evidence_entries_land_where_the_recordings_hold_them():
    """The table holds the evidence writes and records ADR 0235 adds to the stages-on recordings:
    each entry is on a path the committed fixture has, on both engines, and they count as measured,
    the write batches and the stored records apart."""
    loaded = {"key_scope": json.loads((FIXTURES / "key_scope_off_unchanged.json").read_text()),
              "outcome_off": json.loads((FIXTURES / "outcome_off_unchanged.json").read_text())}
    parts = {name: [loaded[name]["RelateStore"], loaded[name]["Neo4jStore"]] for name in loaded}
    parts["write_stages"] = [json.loads((FIXTURES / "write_stages_unchanged.json").read_text())]
    assert Counter(a.recording for a in W0_ADDED) == {"key_scope": 6, "outcome_off": 1, "write_stages": 2}
    assert Counter(n.recording for n in W0_STORE) == {"key_scope": 14, "write_stages": 10}
    assert all(cypher == Q.EVIDENCE_WRITE and params["id"].startswith("evidence:") for a in W0_ADDED for cypher, params in a.call)
    for name, recordings in parts.items():
        for recording in recordings:
            translated = json.dumps(translate(name, recording))
            assert translated.count(json.dumps(Q.EVIDENCE_WRITE)) == sum(len(a.call) for a in W0_ADDED if a.recording == name)
            assert translated.count('"id": "evidence:') - translated.count(json.dumps(Q.EVIDENCE_WRITE)) == \
                sum(1 for n in W0_STORE if n.recording == name)


def _parts(name: str) -> list:
    """The recording `name` as each engine's run holds it (one part for those recorded once)."""
    files = {"default": "off_means_unchanged.json", "reasoning": "off_means_unchanged_reasoning.json",
             "key_scope": "key_scope_off_unchanged.json", "write_stages": "write_stages_unchanged.json"}
    loaded = json.loads((FIXTURES / files[name]).read_text())
    return [loaded["RelateStore"], loaded["Neo4jStore"]] if name == "key_scope" else [loaded]


def test_each_stored_change_is_held_by_every_recording_it_names_and_translated_away():
    """Each `W0_CHANGED` entry's `before` is in every part of the recordings it names (schema version
    2's record in the four that dump the store; the aliases in the two that run resolve); after
    translation none is left and each `after` is there instead, and every recorded alias write is
    translated to the new statement."""
    assert Counter(c.adr for c in W0_CHANGED) == {"0241": 2, "0250": 6}
    for name in sorted({name for c in W0_CHANGED for name in c.recordings}):
        for part in _parts(name):
            held, translated = json.dumps(part, sort_keys=True), json.dumps(translate(name, part), sort_keys=True)
            for change in (c for c in W0_CHANGED if name in c.recordings):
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


def test_each_statement_sent_before_a_recorded_one_lands_before_each_of_them():
    """Each `W0_BEFORE` entry's recorded statement is in every recording it names; after translation
    every store call that held it holds its new form (the replacement's, when a `Replacement`
    changes it too), with the entry's read as the call just before it, or the entry's statement
    just before it in its batch."""
    assert Counter((b.adr, b.placed) for b in W0_BEFORE) == {("0255", Placed.READ): 3, ("0248", Placed.READ): 2,
                                                              ("0248", Placed.BATCHED): 2}
    for name, file in _FILES.items():
        loaded = json.loads((FIXTURES / file).read_text())
        parts = [loaded[engine] for engine in sorted(loaded)] if name not in ("default", "reasoning", "write_stages") \
            else [loaded]
        for entry in (b for b in W0_BEFORE if name in b.recordings):
            replaced = next((r.new for r in W0_STATEMENTS if r.old == entry.recorded and name in r.recordings), ())
            new = replaced[-1] if replaced else entry.recorded
            for part in parts:
                recorded = sum(cypher == entry.recorded for _, cyphers in _calls(part) for cypher in cyphers)
                assert recorded, (name, entry.statement)
                calls = _calls(translate(name, part))
                at = [i for i, (_, cyphers) in enumerate(calls) if new in cyphers]
                assert len(at) == recorded, (name, entry.statement)
                for i in at:
                    cyphers = calls[i][1]
                    if entry.placed is Placed.READ:
                        assert calls[i - 1] == ("read", [entry.statement]), (name, i)
                    else:
                        assert cyphers[cyphers.index(new) - 1] == entry.statement, (name, i)
