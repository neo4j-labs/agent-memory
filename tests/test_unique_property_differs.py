"""Two values of a unique property (the owner's decision of 2026-11-28, D10; ADR 0124;
docs/candidates/decisions-2026-11-28.md section 2), on both backends, with row 24's values on and
the shipped general ontology, whose one unique property is a person's `email`. The pair never
merges on its score: extraction keys the second mention apart, and resolution sends the pair to
the judge with both values shown, or with the judge off leaves it pending. Scripted fakes only."""

from __future__ import annotations

import json
from typing import Any

import pytest

from neo4j_agent_memory.write import runner
from test_write_properties import FACTS, ON, STRICT, Names, axis, live, make, same_as, say, script, tilted
from write_fakes import ScriptedLLM, judge_reply

DANA = script(("fastmail", "Person", "Dana Brooks", {"email": "dana.brooks@fastmail.example"}),
              ("lettings", "Person", "Dana Brooks", {"email": "dbrooks@lettings.example"}),
              ("again", "Person", "Dana Brooks", {"email": "dana.brooks@fastmail.example"}))
FRIEND = "My friend Dana Brooks wrote from dana.brooks@fastmail.example."
LANDLORD = "The landlord Dana Brooks writes from dbrooks@lettings.example."
UNIQUE_DIFFERS = {"method": "property", "property": "email", "class": "unique", "agree": False, "weight": 0.0}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


async def keys(store: Any) -> list[str]:
    rows = await store.read("MATCH (e:Entity) WHERE e.userId = 'u1' AND e.name = 'Dana Brooks' RETURN e.key AS k ORDER BY k", {})
    return [r["k"] for r in rows]


async def test_two_addresses_are_two_entities_and_a_pending_pair_with_the_judge_off(store):
    memory = await make(store, ON, DANA, embedder=Names())
    await say(memory, "u1", "c1", FRIEND)
    await say(memory, "u1", "c2", LANDLORD, start=1)
    result = await memory.flush()
    assert await live(store) == ["Dana Brooks", "Dana Brooks"]
    assert await keys(store) == ["u1|person|dana brooks", "u1|person|dana brooks|email=dbrooks@lettings.example"]
    assert result.stage("extract").written["split_on_conflict"] == 1
    (edge,) = await same_as(store)
    props = edge["props"]
    assert props["status"] == "pending" and props.get("reviewedBy") is None
    assert UNIQUE_DIFFERS in json.loads(props["evidence"])
    assert result.stage("resolve").written["reviews"] == 1 and result.stage("resolve").written["held_for_review"] == 1


async def test_the_same_address_again_goes_to_its_own_entity(store):
    memory = await make(store, ON, DANA, embedder=Names())
    await say(memory, "u1", "c1", FRIEND)
    await say(memory, "u1", "c2", LANDLORD, start=1)
    await say(memory, "u1", "c3", "Dana Brooks wrote again from the fastmail address.", start=2)
    await memory.flush()
    rows = await store.read("MATCH (m:Message)-[:MENTIONS]->(e:Entity {name: 'Dana Brooks'}) "
                            "RETURN e.key AS k, collect(m.id) AS ms ORDER BY k", {})
    assert [(r["k"], sorted(r["ms"])) for r in rows] == [
        ("u1|person|dana brooks", ["c1-0", "c3-2"]), ("u1|person|dana brooks|email=dbrooks@lettings.example", ["c2-1"])]


@pytest.mark.parametrize("answer, outcome", [("no", "rejected"), ("yes", "confirmed")])
async def test_the_judge_decides_and_sees_both_addresses_first(store, answer, outcome):
    # The friend also gets a later detail, which "latest first" would put before the address.
    reply = script(("fastmail", "Person", "Dana Brooks", {"email": "dana.brooks@fastmail.example"}),
                   ("piano", "Person", "Dana Brooks", {"occupation": "piano teacher"}),
                   ("lettings", "Person", "Dana Brooks", {"email": "dbrooks@lettings.example"}))
    llm = ScriptedLLM(reply, by_format={"Judgement": judge_reply(answer, 0.95)})
    memory = await make(store, ON.with_values({"resolve.judge": True}), reply, embedder=Names(), llm=llm)
    await say(memory, "u1", "c1", FRIEND, "Dana Brooks teaches piano now.")
    await say(memory, "u1", "c2", LANDLORD, start=2)
    await memory.flush()
    (asked,) = llm.of("Judgement")
    entries = asked[1]["content"].split("\n\nEntry B\n")
    shown = sorted(entry.split("Known details:\n- ")[1].split(" (said")[0] for entry in entries)
    assert shown == ["email: dana.brooks@fastmail.example", "email: dbrooks@lettings.example"]
    (edge,) = await same_as(store)
    assert edge["props"]["status"] == outcome and edge["props"]["reviewedBy"] == "judge"
    assert len(await live(store)) == (2 if outcome == "rejected" else 1)


@pytest.mark.parametrize("second, merged", [("maria@two.example", False), ("maria@one.example", True)])
async def test_a_unique_difference_stops_a_merge_the_names_would_make(store, second, merged):
    """A pair at auto_merge by its names (one word folded, near-equal name embeddings) with two
    addresses is held for review, not merged; with one address in common it merges as before."""
    close = Names({"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999)})
    reply = script(("one", "Person", "Maria Lopez", {"email": "maria@one.example"}),
                   ("two", "Person", "Maria López", {"email": second}))
    memory = await make(store, ON, reply, embedder=close)
    await say(memory, "u1", "a", "Maria Lopez from one.")
    await say(memory, "u1", "b", "Maria López from two.", start=1)
    result = await memory.flush()
    if merged:
        assert len(await live(store)) == 1
        return
    assert await live(store) == ["Maria Lopez", "Maria López"]
    (edge,) = await same_as(store)
    assert edge["props"]["status"] == "pending" and UNIQUE_DIFFERS in json.loads(edge["props"]["evidence"])
    assert result.stage("resolve").written["held_for_review"] == 1


@pytest.mark.parametrize("cfg", [STRICT, FACTS.with_values({"resolve.enabled": False})])
async def test_with_row_24_off_the_two_mentions_are_one_entity(store, cfg):
    memory = await make(store, cfg, DANA, embedder=Names())
    await say(memory, "u1", "c1", FRIEND)
    await say(memory, "u1", "c2", LANDLORD, start=1)
    await memory.flush()
    assert await keys(store) == ["u1|person|dana brooks"] and await same_as(store) == []


def test_the_comparison_records_the_difference():
    from neo4j_agent_memory.write.properties import Classes, compare, differs, identifier

    cls = Classes(frozenset({("person", "email")}), ())
    exact = ({"email": {identifier("A@x.example")}}, {"email": {identifier("b@y.example")}})
    c = compare("person", {"email": {"a@x.example"}}, {"email": {"b@y.example"}}, cls,
                identifying_weight=0.1, descriptive_weight=0.03, exact=exact)
    assert (c.unique, c.unique_differs, c.evidence) == ([], ["email"], [UNIQUE_DIFFERS])
    both = ({"email": {"a@x.example", "b@y.example"}}, {"email": {"b@y.example"}})
    c = compare("person", both[0], both[1], cls, identifying_weight=0.1, descriptive_weight=0.03, exact=both)
    assert (c.unique, c.unique_differs) == (["email"], [])  # one value in common agrees
    assert differs("person", {"email": "B@Y.example"}, {"email": {"a@x.example"}}, cls)
    assert not differs("person", {"email": "B@Y.example"}, {"email": {"b@y.example"}}, cls)
    assert not differs("person", {"email": "b@y.example"}, {}, cls)  # nothing to differ from
