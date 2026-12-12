"""`forget` removes what the graph-analytics steps wrote for the scope's user whatever the switches
say (ADR 0100). The results are written by a process with the values on; the forget comes from
one with every value off. Both backends: salience by `degree`, path embeddings by `shortest`, and
the structural vectors and edges through the internal writer the readers' tests use. No model."""

from __future__ import annotations

from graph_seed import CONFIG, RecordingStore
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write.structural import write_structure
from test_path_embeddings import Embedder, graph
from support.recording_forget import bounded_forget_statement

ON = CONFIG.with_values({"salience.enabled": True, "path_embeddings.enabled": True,
                         "path_embeddings.method": "shortest"})


async def derived(store, user: str) -> dict[str, int]:
    """How many of each thing the graph rows write the user has."""
    counts = {}
    for name, cypher in (
        ("records", "MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' AND p.userId = $u RETURN count(p) AS n"),
        ("paths", "MATCH (p:EntityPath) WHERE p.userId = $u RETURN count(p) AS n"),
        ("salience", "MATCH (n) WHERE (n:Message OR n:Statement OR n:Entity) AND n.userId = $u "
                     "AND n.salience IS NOT NULL RETURN count(n) AS n"),
        ("vectors", "MATCH (n) WHERE (n:Message OR n:Statement OR n:Entity) AND n.userId = $u "
                    "AND n.structEmbedding IS NOT NULL RETURN count(n) AS n"),
        ("edges", "MATCH (a)-[r:STRUCT_SIMILAR]->() WHERE a.userId = $u RETURN count(r) AS n"),
    ):
        counts[name] = int((await store.read(cypher, {"u": user}))[0]["n"])
    return counts


async def seeded(store) -> tuple[Memory, dict[str, str]]:
    memory = Memory(store, Embedder(), config=ON)
    await memory.setup()
    ids = await graph(memory)
    other = await graph(memory, "u2")
    assert (await memory.flush()).complete
    unit = [1.0, 0.0, 0.0, 0.0]
    for user, seeds in (("u1", ids), ("u2", other)):
        await write_structure(memory, user, {seeds["t1"]: ("Message", unit), seeds["Ana"]: ("Entity", unit)},
                              [(seeds["Ana"], "Entity", seeds["t1"], "Message", 0.9)])
    for user in ("u1", "u2"):
        got = await derived(store, user)
        assert all(got.values()), (user, got)
    return memory, ids


async def test_forget_with_the_values_off_removes_the_graph_analysis_results(store):
    memory, ids = await seeded(store)
    before_u2 = await derived(store, "u2")
    recording = RecordingStore(store)
    off = Memory(recording, Embedder(), config=CONFIG)  # every value off
    await off.forget(Scope("u1", conversation_id="c-u1"))
    assert tuple(recording.writes[-1][1][-len(Q.ANALYSIS_FORGET):]) == Q.ANALYSIS_FORGET
    assert await derived(store, "u1") == dict.fromkeys(before_u2, 0)
    assert await derived(store, "u2") == before_u2  # another user's results are not touched
    kept = await store.read("MATCH (e:Entity {id: $id}) RETURN e.id AS id", {"id": ids["Ana"]})
    assert kept == [{"id": ids["Ana"]}]  # entities stay with a conversation's forget (ADR 0078, rejected)
    # The next flush with the values on computes the user again, without the forgotten conversation.
    assert (await memory.flush()).stage("salience").written["users_run"] == 1
    assert (await derived(store, "u1"))["records"] > 0
    await off.forget(Scope("u1"))
    assert await derived(store, "u1") == dict.fromkeys(before_u2, 0)
    assert await store.read("MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n", {}) == [{"n": 0}]
    assert await derived(store, "u2") == before_u2


async def test_forget_with_every_value_off_on_a_store_the_graph_analytics_never_wrote(store):
    """The statements find nothing there, and nothing else changes."""
    recording = RecordingStore(store)
    off = Memory(recording, Embedder(), config=CONFIG)
    await off.setup()
    await graph(off)
    recording.reset()
    await off.forget(Scope("u1", conversation_id="c-u1"))
    assert len(recording.writes) == 1 and recording.writes[0][0] == "write_batch"
    assert tuple(recording.writes[0][1][-len(Q.ANALYSIS_FORGET):]) == Q.ANALYSIS_FORGET
    recording.reset()
    await off.forget(Scope("u1"))
    sent = [c for call in recording.writes for c in (call[1] if isinstance(call[1], list) else [call[1]])]
    positions = [sent.index(bounded_forget_statement(statement)) for statement in Q.ANALYSIS_FORGET]
    assert positions == sorted(positions)
    assert await store.read("MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n", {}) == [{"n": 0}]
