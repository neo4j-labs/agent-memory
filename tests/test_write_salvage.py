"""`extract.graphrag_salvage` (ADR 0141; docs/candidates/13-ontology-driven-extraction.md, the
section of 2026-11-30): with a schema, a reply that is complete JSON of the graph's shape but has
invalid items keeps its valid part instead of failing the window. Off by default, where every
reply is read, every request sent and every cache key used exactly as before the value existed.

The replies are written for these tests; the fake LLM answers neo4j-graphrag's text prompt."""

from __future__ import annotations

import contextlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM
from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.llm import SALVAGE_MARK
from write_fakes import store_without_evidence as dump  # the cache-served run writes no evidence record
from write_fakes import ScriptedLLM, edge, node

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
OFF = BASE.with_values({"extract.enabled": True, "extract.schema": "general"})
ON = OFF.with_values({"extract.graphrag_salvage": True})
TEXT = "I live in Lisbon and work at Acme."



@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def reply(nodes: Any = (), relationships: Any = ()) -> Any:
    return lambda text: json.dumps({"nodes": list(nodes), "relationships": list(relationships)})


async def ingest(store: Any, cfg: MemoryConfig, answer: Any, *, calls: Any = None, user: str = "u1",
                 prefix: str = "m") -> tuple[Memory, ScriptedLLM]:
    llm = ScriptedLLM(answer)
    memory = Memory(store, None, cfg, llm=llm, clock=lambda: CLOCK, calls=calls)
    await memory.setup()
    await memory.remember(Scope(user, conversation_id=f"c-{user}"),
                          [{"id": f"{prefix}1", "role": "user", "content": TEXT, "created_at": T0}])
    return memory, llm


async def relations(store: Any) -> list[tuple[str, str, str]]:
    rows = await store.read("MATCH (s:Entity)-[r]->(t:Entity) RETURN s.name AS s, type(r) AS type, t.name AS t", {})
    return sorted((r["s"], r["type"], r["t"]) for r in rows)


async def entities(store: Any) -> dict[str, str]:
    return {r["name"]: r["type"] for r in await store.read("MATCH (e:Entity) RETURN e.name AS name, e.type AS type", {})}


USER, LISBON, ACME = node("0", "Person", name="user"), node("1", "Location", name="Lisbon"), node("2", "Organization", name="Acme")
WORKS = edge("0", "2", "WORKS_AT")
# The case measured on 2026-11-30: an endpoint given as an object naming a node, not as its id.
BY_OBJECT = reply([USER, LISBON, ACME], [edge("0", {"name": "Lisbon"}, "LIVES_IN"), WORKS])


def salvage_counts(report: Any) -> tuple[dict[str, int], dict[str, int]]:
    """The report's salvage counts: (written, dropped)."""
    written = {k: v for k, v in report.written.items() if k.startswith("salvage")}
    dropped = {k: v for k, v in report.dropped.items() if k.startswith("salvage")}
    return written, dropped


# --- Off, the default --------------------------------------------------------------------


def test_the_value_is_off_by_default():
    assert MemoryConfig().extract.graphrag_salvage is False
    with pytest.raises(ConfigError, match="extract.graphrag_salvage"):
        BASE.with_values({"extract.graphrag_salvage": "yes"})


async def test_off_an_object_endpoint_still_fails_the_window(store):
    cache = MemoryCache()
    memory, llm = await ingest(store, OFF.with_values({"flush.attempts": 2}), BY_OBJECT, calls=ModelCaller(cache))
    with pytest.raises(ProcessingError, match="not a valid Neo4jGraph"):
        await memory.flush()
    assert len(llm.calls) == 2  # asked again: an unreadable reply is still never cached
    assert len(cache) == 0  # under neither key
    assert await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]
    (cursor,) = await store.read(Q.STAGE_CURSORS, {"stage": "extract"})
    assert cursor["throughIndex"] is None and cursor["failures"] == 1


@pytest.mark.parametrize("structured", [False, True])
async def test_the_requests_and_a_valid_replys_writes_are_the_same_on_or_off(store, tmp_path, structured):
    from neo4j_agent_memory.stores import Neo4jStore, RelateStore

    from conftest import wipe_neo4j

    valid = reply([USER, LISBON, ACME], [edge("0", "1", "LIVES_IN"), WORKS])
    seen = []
    for cfg in (OFF, ON):
        cfg = cfg.with_values({"extract.graphrag_structured_output": structured})
        if isinstance(store, Neo4jStore):
            await wipe_neo4j(store)
            target = store
        else:
            target = await RelateStore.open(tmp_path / f"{cfg.extract.graphrag_salvage}.rl")
        try:
            cache = MemoryCache()
            memory, llm = await ingest(target, cfg, valid, calls=ModelCaller(cache))
            result = await memory.flush()
            seen.append((llm.calls, llm.formats, dict(cache._entries),
                         result.stage("extract"), await dump(target)))
        finally:
            if target is not store:
                await target.close()
    (calls_off, formats_off, keys_off, report_off, dump_off), (calls_on, formats_on, keys_on, report_on, dump_on) = seen
    assert calls_off == calls_on and formats_off == formats_on and keys_off == keys_on
    assert report_off == report_on and dump_off == dump_on
    assert salvage_counts(report_on) == ({}, {})
    assert keys_on and not any(key.endswith(SALVAGE_MARK) for key in keys_on)  # a valid reply: the ordinary key only


# --- On --------------------------------------------------------------------------------


async def test_an_object_endpoint_naming_one_node_is_repaired(store):
    memory, _ = await ingest(store, ON, BY_OBJECT)
    result = await memory.flush()
    report = result.stage("extract")
    assert result.complete
    assert await relations(store) == [("user", "LIVES_IN", "Lisbon"), ("user", "WORKS_AT", "Acme")]
    assert salvage_counts(report) == ({"salvaged_replies": 1, "salvage_repaired_relationships": 1}, {})
    assert report.written["relations_typed"] == 2


async def test_an_object_endpoint_by_id_and_label_is_repaired(store):
    answer = reply([USER, LISBON, ACME], [edge({"id": "0", "label": "Person"}, {"id": 1}, "LIVES_IN"), WORKS])
    memory, _ = await ingest(store, ON, answer)
    report = (await memory.flush()).stage("extract")
    assert await relations(store) == [("user", "LIVES_IN", "Lisbon"), ("user", "WORKS_AT", "Acme")]
    assert salvage_counts(report) == ({"salvaged_replies": 1, "salvage_repaired_relationships": 1}, {})


async def test_an_object_endpoint_naming_two_nodes_is_dropped_not_guessed(store):
    # "Jordan" is a person and a place in this reply; the label settles one endpoint, not the other.
    nodes = [USER, node("1", "Person", name="Jordan"), node("2", "Location", name="Jordan"), ACME]
    answer = reply(nodes, [edge("0", {"name": "Jordan"}, "KNOWS"),
                           edge("0", {"name": "jordan", "label": "Person"}, "KNOWS"), WORKS])
    memory, _ = await ingest(store, ON, answer)
    report = (await memory.flush()).stage("extract")
    assert await relations(store) == [("user", "KNOWS", "Jordan"), ("user", "WORKS_AT", "Acme")]
    rows = await store.read("MATCH (:Entity {name: 'user'})-[:KNOWS]->(t:Entity) RETURN t.type AS type", {})
    assert rows == [{"type": "person"}]
    assert salvage_counts(report) == ({"salvaged_replies": 1, "salvage_repaired_relationships": 1},
                                      {"salvage_ambiguous_endpoint": 1})


async def test_an_object_endpoint_naming_no_node_is_dropped(store):
    answer = reply([USER, LISBON, ACME], [edge("0", {"name": "Porto"}, "LIVES_IN"), edge("0", {"label": "Location"}, "LIVES_IN"),
                                          edge("0", {"id": "9"}, "LIVES_IN"), WORKS])
    memory, _ = await ingest(store, ON, answer)
    report = (await memory.flush()).stage("extract")
    assert await relations(store) == [("user", "WORKS_AT", "Acme")]
    assert await entities(store) == {"user": "person", "Lisbon": "location", "Acme": "organization"}
    assert salvage_counts(report) == ({"salvaged_replies": 1}, {"salvage_unknown_endpoint": 3})


async def test_an_invalid_node_is_dropped_with_its_relationships(store):
    bike = {"id": "3", "properties": {"name": "Bike"}}  # no label
    answer = reply([USER, LISBON, ACME, bike],
                   [edge("0", "1", "LIVES_IN"), edge("0", "3", "OWNS"), edge("0", {"name": "Bike"}, "OWNS"), WORKS,
                    {"type": "KNOWS", "start_node_id": "0"}])  # no end: an invalid relationship
    memory, _ = await ingest(store, ON, answer)
    report = (await memory.flush()).stage("extract")
    assert await entities(store) == {"user": "person", "Lisbon": "location", "Acme": "organization"}
    assert await relations(store) == [("user", "LIVES_IN", "Lisbon"), ("user", "WORKS_AT", "Acme")]
    assert salvage_counts(report) == ({"salvaged_replies": 1}, {"salvage_invalid_node": 1,
                                                                "salvage_touches_dropped_node": 2,
                                                                "salvage_invalid_relationship": 1})


async def test_a_reply_with_nothing_valid_still_fails(store):
    answer = reply([{"id": "0", "properties": {"name": "user"}}], [edge("0", {"name": "user"}, "KNOWS")])
    memory, _ = await ingest(store, ON, answer)
    with pytest.raises(ProcessingError, match="not a valid Neo4jGraph"):
        await memory.flush()
    assert await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]


@pytest.mark.parametrize("text", ["sorry, I cannot help with that",
                                  json.dumps({"entities": [], "nodes": [], "relationships": []}),
                                  json.dumps({"nodes": {"0": {"label": "Person"}}, "relationships": []}),
                                  json.dumps([{"id": "0", "label": "Person"}])])
async def test_a_reply_that_is_not_json_of_the_graphs_shape_still_fails(store, text):
    calls = ModelCaller(MemoryCache())
    memory, llm = await ingest(store, ON.with_values({"flush.attempts": 2}), lambda _: text, calls=calls)
    with pytest.raises(ProcessingError, match="not a valid Neo4jGraph"):
        await memory.flush()
    assert len(llm.calls) == 2  # never cached
    assert await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]




# --- Replies cut short -------------------------------------------------------------------

VALID = json.dumps({"nodes": [USER, LISBON, ACME], "relationships": [edge("0", "1", "LIVES_IN"), WORKS]})
# Each is refused by the extractor's own parse (json_repair completes it, and what it completes is
# not a valid graph) and was salvaged before the review of 2026-11-30; none may be now.
CUT = {
    "mid-relationship": VALID[: VALID.index('"end_node_id": "2"') + len('"end_no')],
    "mid-node": VALID[: VALID.index('"id": "2"') + len('"id": "2", "lab')],
    "after the last relationship": BY_OBJECT("")[:-2],
}


@pytest.mark.parametrize("where", sorted(CUT))
async def test_a_reply_cut_short_still_fails_the_window_and_is_never_cached(store, where):
    cache = MemoryCache()
    memory, llm = await ingest(store, ON.with_values({"flush.attempts": 2}), lambda _: CUT[where], calls=ModelCaller(cache))
    with pytest.raises(ProcessingError, match="not a valid Neo4jGraph"):
        await memory.flush()
    assert len(llm.calls) == 2  # asked again
    assert len(cache) == 0  # under neither key
    assert await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]


# --- The cache: a salvaged reply is kept apart from ordinary replies ---------------------


@contextlib.asynccontextmanager
async def fresh(store: Any, tmp_path: Any, name: str):
    """An empty store of the same backend as `store`, for a second run over a shared cache."""
    from neo4j_agent_memory.stores import Neo4jStore, RelateStore

    from conftest import wipe_neo4j

    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        yield store
        return
    target = await RelateStore.open(tmp_path / f"{name}.rl")
    try:
        yield target
    finally:
        await target.close()


def hits(calls: ModelCaller) -> list[tuple[int, int]]:
    return [(r.requests, r.cache_hits) for r in calls.ledger.rows()]


SALVAGED = ({"salvaged_replies": 1, "salvage_repaired_relationships": 1}, {})


async def test_an_off_run_after_an_on_run_on_a_shared_cache_asks_the_model_again(store, tmp_path):
    cache = MemoryCache()
    memory, _ = await ingest(store, ON, BY_OBJECT, calls=ModelCaller(cache))
    assert salvage_counts((await memory.flush()).stage("extract")) == SALVAGED
    (key,) = cache._entries
    assert key.endswith(SALVAGE_MARK)  # never under the ordinary key
    seen = []
    for name, shared in (("shared", cache), ("alone", MemoryCache())):
        async with fresh(store, tmp_path, name) as target:
            calls = ModelCaller(shared)
            memory, llm = await ingest(target, OFF.with_values({"flush.attempts": 2}), BY_OBJECT, calls=calls)
            with pytest.raises(ProcessingError, match="not a valid Neo4jGraph") as raised:
                await memory.flush()
            assert "a cached reply" not in str(raised.value)
            (cursor,) = await target.read(Q.STAGE_CURSORS, {"stage": "extract"})
            seen.append((llm.calls, llm.formats, str(raised.value), hits(calls), cursor["failures"], await dump(target)))
    # With the cache an on-run filled, the off-run is the off-run with a cache of its own (dc7a52a's).
    assert seen[0] == seen[1] and seen[0][3] == [(2, 0)]
    assert list(cache._entries) == [key]


async def test_an_on_run_after_an_on_run_is_served_the_reply_and_salvages_it_again(store, tmp_path):
    cache = MemoryCache()
    memory, _ = await ingest(store, ON, BY_OBJECT, calls=ModelCaller(cache))
    first = (await memory.flush()).stage("extract")
    stored = await dump(store)
    async with fresh(store, tmp_path, "again") as target:
        again = ModelCaller(cache)
        memory, llm = await ingest(target, ON, BY_OBJECT, calls=again)
        second = (await memory.flush()).stage("extract")
        assert llm.calls == [] and hits(again) == [(0, 1)]
        assert salvage_counts(second) == salvage_counts(first) == SALVAGED
        assert await dump(target) == stored
    assert len(cache) == 1


async def test_an_on_run_after_an_off_run_is_served_its_valid_reply(store, tmp_path):
    cache = MemoryCache()
    valid = reply([USER, LISBON, ACME], [edge("0", "1", "LIVES_IN"), WORKS])
    memory, _ = await ingest(store, OFF, valid, calls=ModelCaller(cache))
    await memory.flush()
    stored = await dump(store)
    (key,) = cache._entries
    assert not key.endswith(SALVAGE_MARK)
    async with fresh(store, tmp_path, "on") as target:
        calls = ModelCaller(cache)
        memory, llm = await ingest(target, ON, BY_OBJECT, calls=calls)  # BY_OBJECT if the model were asked
        report = (await memory.flush()).stage("extract")
        assert llm.calls == [] and hits(calls) == [(0, 1)]
        assert salvage_counts(report) == ({}, {}) and await dump(target) == stored
    assert list(cache._entries) == [key]


async def test_an_on_run_reads_the_ordinary_key_before_the_salvage_key(store, tmp_path):
    cache = MemoryCache()
    memory, _ = await ingest(store, ON, BY_OBJECT, calls=ModelCaller(cache))
    await memory.flush()
    valid = reply([USER, LISBON, ACME], [edge("0", "1", "LIVES_IN"), WORKS])
    async with fresh(store, tmp_path, "off") as target:
        memory, _ = await ingest(target, OFF, valid, calls=ModelCaller(cache))
        await memory.flush()
        stored = await dump(target)
    assert len(cache) == 2  # the salvaged reply's key and the valid reply's
    async with fresh(store, tmp_path, "on") as target:
        calls = ModelCaller(cache)
        memory, llm = await ingest(target, ON, BY_OBJECT, calls=calls)
        report = (await memory.flush()).stage("extract")
        assert llm.calls == [] and hits(calls) == [(0, 1)]
        assert salvage_counts(report) == ({}, {}) and await dump(target) == stored


# --- Matching an endpoint object to a node ------------------------------------------------


async def test_an_object_endpoint_is_not_matched_by_a_normalised_name(store):
    nodes = [USER, node("1", "Organization", name="Acme Inc"), node("2", "Organization", name="The Acme"), LISBON]
    answer = reply(nodes, [edge("0", {"name": "Acme"}, "WORKS_AT"), edge("0", {"name": "acme"}, "WORKS_AT"),
                           edge("0", {"name": " lisbon "}, "LIVES_IN")])
    memory, _ = await ingest(store, ON, answer)
    report = (await memory.flush()).stage("extract")
    assert await relations(store) == [("user", "LIVES_IN", "Lisbon")]
    assert salvage_counts(report) == ({"salvaged_replies": 1, "salvage_repaired_relationships": 1},
                                      {"salvage_unknown_endpoint": 2})


def ends(text: str) -> list[tuple[str, str]]:
    return [(r["start_node_id"], r["end_node_id"]) for r in json.loads(text)["relationships"]]


def test_a_name_names_a_node_only_when_equal_after_trimming_and_case_folding():
    from neo4j_agent_memory.write.graphrag_extract import salvage

    nodes = [USER, node("1", "Organization", name="Acme Inc"), node("2", "Organization", name="The Acme"),
             node("3", "Location", name="Lisbon")]
    text, tally = salvage(json.dumps({"nodes": nodes, "relationships": [
        edge("0", {"name": "Acme"}, "WORKS_AT"),  # not "Acme Inc": a suffix is not dropped
        edge("0", {"name": "acme"}, "WORKS_AT"),  # not "The Acme": an article is not dropped
        edge("0", {"name": "  LISBON\n"}, "LIVES_IN"),
        edge("0", {"properties": {"name": "the acme"}}, "WORKS_AT"),
    ]}), None)
    assert ends(text) == [("0", "3"), ("0", "2")]
    assert tally == {"salvaged_replies": 1, "salvage_repaired_relationships": 2, "salvage_unknown_endpoint": 2}


def test_two_nodes_with_the_same_folded_name_stay_ambiguous():
    from neo4j_agent_memory.write.graphrag_extract import salvage

    nodes = [USER, node("4", "Person", name="Jordan"), node("5", "Person", name=" JORDAN"), ACME]
    text, tally = salvage(json.dumps({"nodes": nodes, "relationships": [
        edge("0", {"name": "jordan"}, "KNOWS"), edge("0", {"name": "Jordan", "label": "Person"}, "KNOWS"), WORKS,
    ]}), None)
    assert ends(text) == [("0", "2")]
    assert tally == {"salvaged_replies": 1, "salvage_ambiguous_endpoint": 2}


def test_an_id_that_is_also_another_nodes_name_is_ambiguous():
    from neo4j_agent_memory.write.graphrag_extract import salvage

    nodes = [USER, node("Acme", "Organization", name="Acme Inc"), node("2", "Organization", name="Acme"),
             node("Lisbon", "Location", name="Lisbon")]
    text, tally = salvage(json.dumps({"nodes": nodes, "relationships": [
        edge("0", {"id": "Acme"}, "WORKS_AT"),  # the node with that id, or the node with that name
        edge("0", {"id": "acme "}, "WORKS_AT"),  # no node has this id; reading it as a name would be a guess
        edge("0", {"id": "Acme", "name": "Acme Inc"}, "WORKS_AT"),  # id and name agree on one node
        edge("0", {"id": "2"}, "WORKS_AT"),  # no node is named "2"
        edge("0", {"id": "Lisbon"}, "LIVES_IN"),  # the node with that id has that name: the same node
    ]}), None)
    assert ends(text) == [("0", "Acme"), ("0", "2"), ("0", "Lisbon")]
    assert tally == {"salvaged_replies": 1, "salvage_repaired_relationships": 3, "salvage_ambiguous_endpoint": 2}


# --- salvage() itself --------------------------------------------------------------------


def test_salvage_reads_only_complete_json_in_either_mode():
    from neo4j_graphrag.components.types import Neo4jGraph

    from neo4j_agent_memory.write.graphrag_extract import salvage

    content = BY_OBJECT("")
    for mode in (None, Neo4jGraph):
        text, tally = salvage(content, mode)
        graph = Neo4jGraph.model_validate_json(text)
        assert [(r.start_node_id, r.end_node_id) for r in graph.relationships] == [("0", "1"), ("0", "2")]
        assert tally == {"salvaged_replies": 1, "salvage_repaired_relationships": 1}
        for cut in CUT.values():
            assert salvage(cut, mode) == (None, {})
    # In text mode a Markdown fence around a complete reply is removed, as fix_invalid_json removes it.
    for fenced in (f"```json\n{content}\n```", f"```\n{content}\n```\n"):
        assert salvage(fenced, None)[0] is not None
        assert salvage(fenced, Neo4jGraph)[0] is None  # structured output is never fenced
    assert salvage(f"```json\n{content[:-2]}", None)[0] is None
    assert salvage(f"The graph: {content}", None)[0] is None  # text around it is not stripped


def test_salvage_keeps_the_models_own_values():
    from neo4j_agent_memory.write.graphrag_extract import salvage

    lisbon = node("1", "Location", name="Lisbon", description="Where the user lives.")
    text, _ = salvage(json.dumps({"nodes": [USER, lisbon], "relationships": [edge("0", {"name": "Lisbon"}, "LIVES_IN", since="2020")]}), None)
    assert json.loads(text) == {"nodes": [USER, lisbon], "relationships": [edge("0", "1", "LIVES_IN", since="2020")]}
