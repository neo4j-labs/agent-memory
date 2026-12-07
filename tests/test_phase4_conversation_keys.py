"""The neo4j-graphrag resolver and KG writer over a store whose entities the extract stage keyed
by conversation (`extract.key_scope = "conversation"`; ADR 0154,
docs/candidates/12-conversation-scoped-entity-keys.md), on both backends.

ADR 0154's compliance rules read here:
- "no pair of entities of one type matched as exact, where at least one of the two keys has a
  conversation part, is merged without the judge's confident 'yes'" (Decision; item 2, P2). The hold
  reads the keys in the store, not the configuration, and with the judge off such pairs are left
  pending ("Not decided"; specification 4.2, 4.6 item 1, 4.10);
- an explicit entity is held like any other same-name entity (item 3, P3), and "add_entity never
  writes a key with a conversation part"; `MemoryKGWriter` writes exactly `add_entity`'s writes.

The store is built by the extract stage alone (`runner.flush` with only that stage), so the
resolver is the first to meet the same-name pairs. The judge is a scripted fake; the entities and
messages are invented for this file.
"""

from __future__ import annotations

import json
from typing import Any

from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemoryEntityResolver, MemoryKGWriter
from neo4j_agent_memory.keys import key_parts
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.resolve import SAME_NAME_V1
from phase4_support import CONFIG
from test_conversation_keys import CLOCK, CONV, calls, edges, eid, entry, judge, key, llm, naming, nodes, say

U = Scope("u1")
NAME = "odile"  # the normalised name
SHARED = "Harbour Street"  # the specific detail two of the conversations share beyond the name


def model(rules: Any = ()) -> Any:
    return llm(naming(("Odile", "person")), judge(rules))


async def built(store: Any, judge_model: Any) -> Memory:
    """Odile in conversations a, b and c (three conversation keys) and Odile written by the KG writer;
    nothing resolved yet."""
    memory = Memory(store, None, CONV, llm=judge_model, clock=lambda: CLOCK)
    await memory.setup()
    await say(memory, "u1", "a", f"Odile teaches piano at the {SHARED} school.")
    await say(memory, "u1", "b", f"Odile played piano at the {SHARED} school concert.", start=1)
    await say(memory, "u1", "c", "Odile repaired my bicycle.", start=2)
    await runner.flush(memory, [runner._extract(memory)])  # the extract stage alone: no resolution
    await MemoryKGWriter(memory, U).run(Neo4jGraph(nodes=[
        Neo4jNode(id="1", label="Person", properties={"name": "Odile", "description": "my neighbour"})]))
    assert calls(judge_model) == []
    return memory


async def test_the_writer_keeps_the_user_level_key_beside_conversation_keys(store):
    """ADR 0154 item 3 and item 5: the explicit entity keeps the three-part key, and writing it
    touches no conversation entity of the name (specification 4.5: `add_entity` creates or updates
    only the entity it stores)."""
    memory = await built(store, model())
    found = {n["key"]: n for n in await nodes(store, "Odile")}
    assert sorted(found) == sorted([key(None, NAME), key("a", NAME), key("b", NAME), key("c", NAME)])
    assert key_parts(key(None, NAME))[1] is None and found[key(None, NAME)]["description"] == "my neighbour"
    assert all(found[key(c, NAME)].get("description") is None for c in "abc")
    again = await MemoryKGWriter(memory, U).run(Neo4jGraph(nodes=[
        Neo4jNode(id="1", label="Person", properties={"name": "Odile", "description": "my old neighbour"})]))
    assert again.metadata["entity_ids"] == [eid(None, NAME)]
    found = {n["key"]: n for n in await nodes(store, "Odile")}
    assert found[key(None, NAME)]["description"] == "my old neighbour"
    assert all(found[key(c, NAME)].get("description") is None and not found[key(c, NAME)].get("mergedInto")
               for c in "abc")


async def test_with_the_judge_off_the_resolver_merges_no_held_pair(store):
    """A resolver over a default configuration (resolve.judge off, extract.key_scope "user"): every
    pair of the four same-name entities has a conversation part on at least one key, so none is
    merged; each is left pending (specification 4.10: the hold reads the keys, and with the judge off
    those pairs are left pending)."""
    await built(store, model())
    resolver = MemoryEntityResolver(Memory(store, None, CONFIG, clock=lambda: CLOCK), U)
    stats = await resolver.run()
    assert (stats.number_of_nodes_to_resolve, stats.number_of_created_nodes) == (4, 4)
    assert resolver.last_report.written.get("merges", 0) == 0
    assert all(not n.get("mergedInto") for n in await nodes(store, "Odile"))
    found = await edges(store)
    ids = [key(None, NAME), *(key(c, NAME) for c in "abc")]
    assert {frozenset((r["a"], r["b"])) for r in found} == {frozenset((x, y)) for x in ids for y in ids if x < y}
    assert {r["props"]["status"] for r in found} == {"pending"}


async def test_with_the_judge_on_only_a_confident_yes_joins(store):
    """With the judge on, every held pair goes to the judge with the same-name prompt, and only the
    pair it answers "yes" for, the two conversations sharing a specific detail, is joined. The pairs
    it leaves unsure ("no" at 0.5), the explicit entity's among them, stay apart and pending."""
    both = lambda entries: SHARED in entry(entries, "A") and SHARED in entry(entries, "B")  # noqa: E731
    judge_model = model([(both, "yes", 0.9)])
    memory = await built(store, judge_model)
    resolver = MemoryEntityResolver(memory, U)
    await resolver.run()
    asked = calls(judge_model)
    assert asked and {system for system, _ in asked} == {SAME_NAME_V1.replace("{type}", "person")}
    assert resolver.last_report.written["merges"] == 1
    found = {n["key"]: n for n in await nodes(store, "Odile")}
    merged = {k: n["mergedInto"] for k, n in found.items() if n.get("mergedInto")}
    assert len(merged) == 1 and set(merged) <= {key("a", NAME), key("b", NAME)}
    survivor = (set([key("a", NAME), key("b", NAME)]) - set(merged)).pop()
    assert next(iter(merged.values())) == found[survivor]["id"]
    assert not found[key("c", NAME)].get("mergedInto") and not found[key(None, NAME)].get("mergedInto")
    rows = await edges(store)
    confirmed = [r for r in rows if r["props"]["status"] == "confirmed"]
    assert [frozenset((r["a"], r["b"])) for r in confirmed] == [frozenset((key("a", NAME), key("b", NAME)))]
    (edge,) = confirmed
    verdicts = [i for i in edge["props"]["evidence"] if i.get("method") == "llm"]
    assert verdicts[-1]["answer"] == "yes" and verdicts[-1]["confidence"] == 0.9
    assert edge["props"]["reviewedBy"] == "judge"
    assert {r["props"]["status"] for r in rows} == {"confirmed", "pending"}
    for r in rows:  # every edge the resolver wrote carries the judge's verdict
        assert any(i.get("method") == "llm" for i in r["props"]["evidence"]), json.dumps(r["props"])
