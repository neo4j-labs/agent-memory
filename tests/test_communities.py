"""Entity communities: the `communities` step `flush()` runs after the window stages. GDS parts run
on Neo4j only; the refusal, the readers' data (`write_partition`) and `forget()` on both
backends."""

from __future__ import annotations

import pytest

from graph_seed import CONFIG, RecordingStore, communities_of, entity, groups, partition, say
from neo4j_agent_memory import ConfigError, FlushResult, Memory, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.write import communities as C
from support.recording_forget import bounded_forget_statement

ON = CONFIG.with_values({"communities.enabled": True})
TWO_GROUPS = [["Ana", "Bruno", "Carla"], ["Dmitri", "Eva", "Femi"]]


async def flushed(memory: Memory) -> FlushResult:
    return await memory.flush()


# --- Off, and no Graph Data Science ---------------------------------------------------------


async def test_communities_off_changes_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=CONFIG)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    recording.reset()
    assert await memory.flush() == FlushResult((), 0, 0)
    assert recording.calls == []
    await memory.forget(Scope("u1"))
    sent = [c for call in recording.writes for c in (call[1] if isinstance(call[1], list) else [call[1]])]
    # forget() sends its fixed list whatever the switches say (ADR 0100), bounded for a whole user;
    # nothing else of the communities step.
    statements = Q.forget_statements(Scope("u1"))
    forget = {*statements, *(bounded_forget_statement(statement) for statement in statements)}
    rest = [cypher for cypher in sent if cypher not in forget]
    assert not any("Community" in cypher for cypher in rest)


async def test_communities_on_relate_raise_config_error_before_any_write(tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    inner = await RelateStore.open(tmp_path / "s.rl")
    recording = RecordingStore(inner)
    memory = Memory(recording, config=ON)
    try:
        await memory.setup()
        await groups(memory, "u1", TWO_GROUPS)
        recording.reset()
        with pytest.raises(ConfigError, match="communities.enabled needs Graph Data Science"):
            await memory.flush()
        assert recording.calls == [("read", Q.Gds.VERSION)]
    finally:
        await memory.close()


async def test_a_store_without_gds_is_refused_the_same():
    from test_analytics import NoGdsStore

    with pytest.raises(ConfigError, match="communities.enabled"):
        await Memory(NoGdsStore(), config=ON).flush()


# --- The edge list ------------------------------------------------------------------------


def test_edges_and_weights():
    entities = [{"id": i, "mergedInto": None, "normName": i, "type": "person"} for i in ("a", "b", "c", "d", "e")]
    entities += [{"id": "u", "mergedInto": None, "normName": "user", "type": "Person"},
                 {"id": "t", "mergedInto": "a", "normName": "t", "type": "person"},
                 {"id": "x", "mergedInto": "gone", "normName": "x", "type": "person"}]
    mentions = [
        {"sourceId": "m1", "entityId": "a"}, {"sourceId": "m1", "entityId": "b"}, {"sourceId": "m1", "entityId": "c"},
        {"sourceId": "m1", "entityId": "u"},  # the user's entity is no node
        {"sourceId": "m2", "entityId": "t"}, {"sourceId": "m2", "entityId": "d"},  # a tombstone counts for its survivor
        {"sourceId": "m3", "entityId": "x"}, {"sourceId": "m3", "entityId": "e"},  # an end with no live target is dropped
        {"sourceId": "m4", "entityId": "other-user"}, {"sourceId": "m4", "entityId": "e"},
    ]
    long = [{"sourceId": "m5", "entityId": i} for i in ("a", "b", "c", "d", "e")]
    relations = [{"source": "d", "target": "e", "type": "KNOWS"}, {"source": "a", "target": "u", "type": "KNOWS"}]
    config = CONFIG.with_values({"communities.max_mentions": 4}).communities
    nodes, edges = C.build_graph(entities, mentions + long, [], relations, config)
    assert nodes == ["a", "b", "c", "d", "e"]
    weights = {(nodes[int(i)], nodes[int(j)]): w for i, j, w in edges}
    assert weights == {("a", "b"): 0.5, ("a", "c"): 0.5, ("b", "c"): 0.5, ("a", "d"): 1.0, ("d", "e"): 1.0}
    about = [{"sourceId": "s1", "entityId": "a"}, {"sourceId": "s1", "entityId": "b"}]
    _, with_statement = C.build_graph(entities, mentions, about, [], config)
    assert {(nodes[int(i)], nodes[int(j)]): w for i, j, w in with_statement}[("a", "b")] == 1.5


# --- On Neo4j with Graph Data Science ---------------------------------------------------------


async def test_communities_are_written_with_their_members(neo4j_store):
    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    ids = await groups(memory, "u1", TWO_GROUPS)
    await entity(memory, "u1", "Loner")
    result = await memory.flush()
    report = result.stage("communities")
    assert result.passes == 0 and result.unindexed == 0 and [r.stage for r in result.stages] == ["communities"]
    assert report.written["users_run"] == 1 and report.written["communities"] == 2 and report.written["members"] == 6
    found = await communities_of(neo4j_store, "u1")
    assert partition(found) == {frozenset(TWO_GROUPS[0]), frozenset(TWO_GROUPS[1])}
    rows = await neo4j_store.read("MATCH (c:Community) RETURN c.id AS id, c.size AS size, c.userId AS u, c.algorithm AS a, "
                                  "c.runSize AS runSize, c.runConfig AS runConfig, c.runHash AS runHash", {})
    assert {r["size"] for r in rows} == {3} and {r["u"] for r in rows} == {"u1"} and {r["a"] for r in rows} == {"leiden"}
    assert len({(r["runSize"], r["runConfig"], r["runHash"]) for r in rows}) == 1 and rows[0]["runSize"] > 0
    for members in TWO_GROUPS:
        assert C.community_id("u1", sorted(ids[n] for n in members)) in found
    # The user's own entity and the singleton are in no community.
    assert not await neo4j_store.read("MATCH (e:Entity)-[:IN_COMMUNITY]->() WHERE e.name IN ['user', 'Loner'] RETURN e", {})


async def test_flush_with_only_communities_on_skips_the_passes(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    recording.reset()
    result = await memory.flush()
    assert result.passes == 0 and [r.stage for r in result.stages] == ["communities"]
    read = [call[1] for call in recording.calls if call[0] == "read"]
    assert Q.UNINDEXED_MESSAGES not in read and Q.FLUSH_CONVERSATIONS not in read
    assert read[0] == Q.Gds.VERSION


async def test_label_propagation(neo4j_store):
    memory = Memory(neo4j_store, config=ON.with_values({"communities.algorithm": "label_propagation"}))
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    found = await communities_of(neo4j_store, "u1")
    assert partition(found) == {frozenset(TWO_GROUPS[0]), frozenset(TWO_GROUPS[1])}
    assert {r["a"] for r in await neo4j_store.read("MATCH (c:Community) RETURN c.algorithm AS a", {})} == {"label_propagation"}


async def test_user_isolation(neo4j_store):
    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await groups(memory, "u2", TWO_GROUPS)
    await memory.flush()
    mixed = await neo4j_store.read("MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community) WHERE e.userId <> c.userId RETURN e", {})
    assert mixed == []
    one, two = await communities_of(neo4j_store, "u1"), await communities_of(neo4j_store, "u2")
    assert partition(one) == partition(two) and not set(one) & set(two)


async def test_shared_entities_get_no_community(neo4j_store):
    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    await groups(memory, "", TWO_GROUPS, user_entity=False)
    result = await memory.flush()
    assert await neo4j_store.read("MATCH (c:Community) RETURN c", {}) == []
    assert "nothing to analyse: no user has two entities" in result.stage("communities").notes


async def test_partition_is_deterministic(neo4j_store):
    async def build(order):
        from conftest import wipe_neo4j

        await wipe_neo4j(neo4j_store)
        memory = Memory(neo4j_store, config=ON)
        await memory.setup()
        await groups(memory, "u1", order)
        await memory.flush()
        return set(await communities_of(neo4j_store, "u1"))

    first = await build(TWO_GROUPS)
    assert await build(TWO_GROUPS) == first
    assert await build([list(reversed(TWO_GROUPS[1])), list(reversed(TWO_GROUPS[0]))]) == first


async def test_second_flush_makes_no_gds_call_and_no_write(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    recording.reset()
    second = await memory.flush()
    assert recording.writes == [] and recording.gds == [Q.Gds.VERSION, Q.GdsGraph.STALE_PROJECTIONS]
    assert second.stage("communities").written == {"users_current": 1}


async def test_second_flush_writes_nothing_for_a_user_with_no_community(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=ON)
    await memory.setup()
    await entity(memory, "u1", "Ana")
    await entity(memory, "u1", "Bruno")  # two entities, no edge
    for _ in range(2):
        recording.reset()
        await memory.flush()
        assert recording.writes == [] and recording.gds == [Q.Gds.VERSION, Q.GdsGraph.STALE_PROJECTIONS]


async def test_rerun_threshold(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=ON.with_values({"communities.rerun_fraction": 0.5}))
    await memory.setup()
    ids = await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    # A little growth: below half the graph's size, nothing is computed again.
    await say(memory, "u1", "Ana and Bruno", [ids["Ana"], ids["Bruno"]])
    recording.reset()
    assert (await memory.flush()).stage("communities").written == {"users_current": 1}
    assert Q.GdsGraph.PROJECT_EDGES not in recording.gds
    # At rerun_fraction 0 any change runs it again.
    memory.config = memory.config.with_values({"communities.rerun_fraction": 0.0})
    recording.reset()
    assert (await memory.flush()).stage("communities").written.get("users_run") == 1
    # A change of an algorithm value runs every user again.
    memory.config = memory.config.with_values({"communities.gamma": 0.5})
    assert (await memory.flush()).stage("communities").written.get("users_run") == 1


async def test_same_graph_touches_only_run_size(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=ON.with_values({"communities.rerun_fraction": 0.0}))
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    before = set(await communities_of(neo4j_store, "u1"))
    await entity(memory, "u1", "Loner")  # the size moves, the edge list does not
    recording.reset()
    report = (await memory.flush()).stage("communities")
    assert report.written == {"users_unchanged_graph": 1}
    assert Q.GdsGraph.PROJECT_EDGES not in recording.gds
    # The update checks its lease and takes the per-user analysis lock in the same transaction.
    assert recording.writes == [
        ("write", Q.FLUSH_CLAIM),
        ("write_batch", [Q.FLUSH_GUARD, Q.ANALYSIS_LOCK, Q.COMMUNITY_RUN_TOUCH]),
        ("write", Q.FLUSH_RELEASE),
    ]
    assert set(await communities_of(neo4j_store, "u1")) == before


async def test_unchanged_community_keeps_its_id(neo4j_store):
    memory = Memory(neo4j_store, config=ON.with_values({"communities.rerun_fraction": 0.0}))
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    before = await communities_of(neo4j_store, "u1")
    await neo4j_store.write("MATCH (c:Community) SET c.marker = 1", {})
    # A member joins the second group; an unrelated pair appears.
    ids = await groups(memory, "u1", [["Dmitri", "Eva", "Femi", "Gus"], ["Hal", "Ivo"]], user_entity=False)
    await memory.flush()
    after = await communities_of(neo4j_store, "u1")
    first = next(c for c, names in before.items() if names == sorted(TWO_GROUPS[0]))
    assert after[first] == sorted(TWO_GROUPS[0])
    kept = await neo4j_store.read("MATCH (c:Community {id: $id}) RETURN c.marker AS m", {"id": first})
    assert kept == [{"m": 1}]  # the same node
    changed = next(c for c, names in before.items() if names == sorted(TWO_GROUPS[1]))
    assert changed not in after and sorted(["Dmitri", "Eva", "Femi", "Gus"]) in after.values()
    assert ids["Gus"]


async def test_merge_moves_membership_to_the_survivor(neo4j_store):
    memory = Memory(neo4j_store, config=ON.with_values({"communities.rerun_fraction": 0.0}))
    await memory.setup()
    ids = await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    await memory.long_term.merge_duplicate_entities(Scope("u1"), ids["Bruno"], ids["Ana"])
    await memory.flush()
    found = await communities_of(neo4j_store, "u1")
    assert partition(found) == {frozenset({"Ana", "Carla"}), frozenset(TWO_GROUPS[1])}
    stale = await neo4j_store.read("MATCH (e:Entity {id: $id})-[:IN_COMMUNITY]->() RETURN e", {"id": ids["Bruno"]})
    assert stale == []


async def test_a_failing_user_fails_the_flush_and_the_next_flush_completes_it(neo4j_store):
    failing = {"on": True}

    def fail(kind, payload):
        return (failing["on"] and kind == "write_batch"
                and any(cypher == Q.COMMUNITIES_WRITE and params["userId"] == "u2" for cypher, params in payload))

    recording = RecordingStore(neo4j_store, fail=fail)
    memory = Memory(recording, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await groups(memory, "u2", TWO_GROUPS)
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    report = raised.value.result.stage("communities")
    assert len(report.failed) == 1 and report.failed[0].startswith("user u2:")
    assert len(await communities_of(neo4j_store, "u1")) == 2 and await communities_of(neo4j_store, "u2") == {}
    failing["on"] = False
    report = (await memory.flush()).stage("communities")
    assert report.written == {"users_current": 1, "users_run": 1, "communities": 2, "members": 6, "projected_edges": 6}
    assert len(await communities_of(neo4j_store, "u2")) == 2


async def test_projection_is_dropped_on_error(neo4j_store):
    def fail(kind, payload):
        return kind == "read" and payload[0] == Q.GdsGraph.LEIDEN_STREAM

    memory = Memory(RecordingStore(neo4j_store, fail=fail), config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    with pytest.raises(ProcessingError):
        await memory.flush()
    left = await neo4j_store.read(Q.GdsGraph.GRAPH_LIST, {})
    assert not [row for row in left if row["graphName"].startswith("nam-")]


async def test_orphaned_communities_are_removed(neo4j_store):
    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    # A user's memory removed while leaving the communities, as a forget() with the switch off
    # did before ADR 0100 (forget now always takes them): the flush removes the orphans.
    await neo4j_store.write("MATCH (n) WHERE n.userId = 'u1' AND NOT n:Community DETACH DELETE n", {})
    assert len(await communities_of(neo4j_store, "u1")) == 0
    assert len(await neo4j_store.read("MATCH (c:Community) RETURN c", {})) == 2
    report = (await memory.flush()).stage("communities")
    assert report.written == {"users_removed": 1}
    assert await neo4j_store.read("MATCH (c:Community) RETURN c", {}) == []


async def test_run_user_communities(neo4j_store):
    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    report = await C.run_user_communities(memory, "u1")
    assert report.written["communities"] == 2
    assert (await C.run_user_communities(memory, "u1")).written == {"users_current": 1}
    assert (await C.run_user_communities(memory, "u1", force=True)).written == {"users_unchanged_graph": 1}


async def test_snapshot_keeps_communities(neo4j_store, tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    memory = Memory(neo4j_store, config=ON)
    await memory.setup()
    await groups(memory, "u1", TWO_GROUPS)
    await memory.flush()
    await snapshot_graph(neo4j_store, tmp_path / "snap.jsonl")
    relate = await RelateStore.open(tmp_path / "copy.rl")
    try:
        await Memory(relate, config=CONFIG).setup()
        await restore_graph(relate, tmp_path / "snap.jsonl")
        assert partition(await communities_of(relate, "u1")) == partition(await communities_of(neo4j_store, "u1"))
    finally:
        await relate.close()


# --- Both backends: forget() and the partition written without GDS ------------------------------


async def test_forget_user_removes_communities(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=ON)
    await memory.setup()
    ids = await groups(memory, "u1", TWO_GROUPS)
    await groups(memory, "u2", TWO_GROUPS)
    await C.write_partition(memory, "u1", [[ids[n] for n in g] for g in TWO_GROUPS])
    u2 = {row["name"]: row["id"] for row in await store.read("MATCH (e:Entity {userId: 'u2'}) RETURN e.name AS name, e.id AS id", {})}
    await C.write_partition(memory, "u2", [[u2[n] for n in g] for g in TWO_GROUPS])
    recording.reset()
    await memory.forget(Scope("u1"))
    # Followed by the graph-analytics statements (ADR 0105), each bounded in its own transaction.
    sent = [c for call in recording.writes for c in (call[1] if isinstance(call[1], list) else [call[1]])]
    expected = [Q.DELETE_SCOPE_COMMUNITIES, *Q.ANALYSIS_FORGET]
    positions = [sent.index(bounded_forget_statement(statement)) for statement in expected]
    assert positions == sorted(positions)
    left = await store.read("MATCH (c:Community) RETURN DISTINCT c.userId AS u", {})
    assert left == [{"u": "u2"}]
    # With the switches off, forget() still takes the user's communities (ADR 0100), then the graph deletes.
    recording.reset()
    await Memory(recording, config=CONFIG).forget(Scope("u2"))
    sent = [c for call in recording.writes for c in (call[1] if isinstance(call[1], list) else [call[1]])]
    positions = [sent.index(bounded_forget_statement(statement)) for statement in expected]
    assert positions == sorted(positions)
    assert await store.read("MATCH (c:Community) RETURN c.id AS id", {}) == []
