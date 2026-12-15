"""`short_term.delete_message` removes what was derived only from the message (ADR 0123), on both
backends. The derived items are written by a real flush (scripted fakes,
`test_write_read_integration.everything`). No real model."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from support.recording import RecordingStore, dump

T0 = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


async def make(store: Any, config: MemoryConfig = BASE, **kwargs: Any) -> Memory:
    memory = Memory(store, config=config, clock=lambda: T0 + timedelta(days=30), **kwargs)
    await memory.setup()
    return memory


async def turns(memory: Memory, user: str, conversation: str, *texts: str, role: str = "user") -> list[str]:
    rows = [{"id": f"{conversation}-{i}", "role": role, "content": text, "created_at": T0 + timedelta(hours=i)}
            for i, text in enumerate(texts)]
    return [m.id for m in await memory.remember(Scope(user, conversation_id=conversation), rows)]


async def ids_of(store: Any, cypher: str, **params: Any) -> list[str]:
    return sorted(row["id"] for row in await store.read(cypher, params))


async def one(store: Any, cypher: str, **params: Any) -> Any:
    rows = await store.read(cypher, params)
    assert len(rows) == 1, rows
    return rows[0]["v"]


# --- Every value off --------------------------------------------------------------------------


async def test_the_fixed_list_and_nothing_else_with_every_value_off(store):
    memory = await make(store)
    await turns(memory, "u1", "c1", "first", "second", "third")
    await turns(memory, "u2", "c9", "another user's")
    before = await dump(store)
    recording = RecordingStore(store)
    reader = Memory(recording, config=BASE)
    assert await reader.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-1") is True
    [batch] = [call for call in recording.calls if call[0] == "write_batch"]
    from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
    from neo4j_agent_memory.stores.base import abort_on_refusal

    assert [cypher for cypher, _ in batch[1]] == [
        abort_on_refusal(Q.FORGET_WRITE_GUARD, WRITE_GUARD_REASONS),
        abort_on_refusal(Q.REFLECTION_INPUT_GUARD, WRITE_GUARD_REASONS),
        Q.ERASE_RELATION_SOURCES["message"], *Q.delete_message_statements(Scope("u1")),
    ]
    params = batch[1][3][1]
    assert (params["messageId"], params["conversationId"], params["messageIndex"], params["userId"]) == ("c1-1", "c1", 1, "u1")
    assert (params["drawnObservations"], params["drawnReflections"], params["drawnUserReflections"]) == ([], [], [])
    after = await dump(store)
    gone = [n for n in before["nodes"] if n not in after["nodes"]]
    assert [n["props"]["id"] for n in gone] == ["c1-1"] and all(n in before["nodes"] for n in after["nodes"])
    lost = [r for r in before["relationships"] if r not in after["relationships"]]
    assert [(r["type"], r["bid"]) for r in lost] == [("HAS_MESSAGE", "c1-1")]


async def test_a_message_that_is_not_the_scopes_deletes_nothing_and_sends_nothing(store):
    memory = await make(store)
    await turns(memory, "u1", "c1", "first")
    await turns(memory, "u1", "c2", "second")
    await turns(memory, "u2", "c9", "another user's")
    recording = RecordingStore(store)
    other = Memory(recording, config=BASE)
    for scope, message in ((Scope("u2"), "c1-0"), (Scope("u1", conversation_id="c2"), "c1-0"), (Scope("u1"), "nothing"),
                           (Scope(""), "c1-0")):
        assert await other.short_term.delete_message(scope, message) is False, (scope, message)
    assert [call[0] for call in recording.calls] == ["read"] * 8  # a job lookup and the find per call
    assert await ids_of(store, "MATCH (m:Message) RETURN m.id AS id") == ["c1-0", "c2-0", "c9-0"]


# --- A store as the stages leave it, seeded --------------------------------------------------------

SEED = """
MATCH (m0:Message {id: 'c1-0'}), (m1:Message {id: 'c1-1'}), (m2:Message {id: 'c1-2'}), (s0:Message {id: 'c1-3'}),
      (x0:Message {id: 'c2-0'}), (o9:Message {id: 'c9-0'}), (c1:Conversation {id: 'c1'})
CREATE (only:Statement:Fact {id: 'st-only', userId: 'u1', conversationId: 'c1', text: 'only from c1-1',
        saidAt: $t1, retention: 'archived', retentionReason: 'age', retentionPolicy: 'age'})
CREATE (only)-[:EXTRACTED_FROM]->(m1)
CREATE (both:Statement:Fact {id: 'st-both', userId: 'u1', conversationId: 'c1', text: 'from c1-1 and c1-2'})
CREATE (both)-[:EXTRACTED_FROM]->(m1) CREATE (both)-[:EXTRACTED_FROM]->(m2)
CREATE (prop:Statement:Fact {id: 'pf-only', kind: 'property', userId: 'u1', conversationId: 'c1', text: 'Ana, employer: Acme',
        predicate: 'employer', object: 'Acme'})
CREATE (prop)-[:EXTRACTED_FROM]->(m1)
CREATE (explicit:Statement:Fact {id: 'st-explicit', userId: 'u1', conversationId: 'c1', text: 'stored by the caller'})
CREATE (early:Statement:Fact {id: 'st-early', userId: 'u1', conversationId: 'c2', text: 'earlier value', saidAt: $t0,
        validUntil: $t1, retention: 'archived', retentionReason: 'covered:superseded', retentionPolicy: 'relevance'})
CREATE (early)-[:EXTRACTED_FROM]->(x0)
CREATE (early)-[:SUPERSEDED_BY {closed: true}]->(only)
CREATE (ana:Entity {id: 'ana', key: 'u1|person|ana', userId: 'u1', name: 'Ana', normName: 'ana', type: 'person', mentionCount: 3})
CREATE (bo:Entity {id: 'bo', key: 'u1|person|bo', userId: 'u1', name: 'Bo', normName: 'bo', type: 'person', mentionCount: 1})
CREATE (m1)-[:MENTIONS]->(ana) CREATE (m2)-[:MENTIONS]->(ana) CREATE (x0)-[:MENTIONS]->(ana) CREATE (m1)-[:MENTIONS]->(bo)
CREATE (ana)-[:EXTRACTED_FROM]->(m1) CREATE (only)-[:ABOUT]->(ana)
CREATE (ana)-[:KNOWS {id: 'r1', sourceMessages: ['c1-1', 'c1-2']}]->(bo)
CREATE (bo)-[:KNOWS {id: 'r2', sourceMessages: ['c1-1']}]->(ana)
CREATE (rule1:Statement:Rule {id: 'rule-only', userId: 'u1', text: 'Be brief.'}) CREATE (rule1)-[:GROUNDED_IN {sourceType: 'Message'}]->(s0)
CREATE (rule2:Statement:Rule {id: 'rule-two', userId: 'u1', text: 'Be kind.'})
CREATE (rule2)-[:GROUNDED_IN {sourceType: 'Message'}]->(s0) CREATE (rule2)-[:GROUNDED_IN {sourceType: 'Message'}]->(x0)
CREATE (oa:Observation {id: 'obs-only', conversationId: 'c1', sourceMsgIds: ['c1-3'], content: 'a system note'})
CREATE (ob:Observation {id: 'obs-many', conversationId: 'c1', sourceMsgIds: ['c1-0', 'c1-1', 'c1-2'], content: 'a talk'})
CREATE (c1)-[:HAS_OBSERVATION]->(oa) CREATE (c1)-[:HAS_OBSERVATION]->(ob)
CREATE (ra:Reflection {id: 'refl-only', conversationId: 'c1', sourceObsIds: ['obs-only'], content: 'on the note'})
CREATE (rb:Reflection {id: 'refl-both', conversationId: 'c1', sourceObsIds: ['obs-only', 'obs-many'], content: 'on both'})
CREATE (c1)-[:HAS_REFLECTION]->(ra) CREATE (c1)-[:HAS_REFLECTION]->(rb)
CREATE (pa:Reflection {id: 'period-only', userId: 'u1', kind: 'period', sourceIds: ['refl-only'], content: 'a week'})
CREATE (pa)-[:GROUNDED_IN]->(ra)
CREATE (rec:Reflection {id: 'recurring-only', userId: 'u1', kind: 'recurring', sourceIds: ['period-only'], content: 'always'})
CREATE (rec)-[:GROUNDED_IN]->(pa)
CREATE (pb:Reflection {id: 'period-both', userId: 'u1', kind: 'period', sourceIds: ['obs-only', 'obs-many'], content: 'a month'})
CREATE (pb)-[:GROUNDED_IN]->(oa) CREATE (pb)-[:GROUNDED_IN]->(ob)
CREATE (:PipelineMeta {id: 'stage:distill:c1', workspaceId: '', stage: 'distill', conversationId: 'c1', userId: 'u1',
        throughIndex: 2, throughId: 'c1-2', throughCount: 3})
CREATE (:PipelineMeta {id: 'stage:extract:c1', workspaceId: '', stage: 'extract', conversationId: 'c1', userId: 'u1',
        throughIndex: 0, throughId: 'c1-0', throughCount: 1})
CREATE (:PipelineMeta {id: 'analysis:salience:u1', workspaceId: '', step: 'salience', userId: 'u1', runHash: 'h'})
CREATE (:PipelineMeta {id: 'analysis:salience:u2', workspaceId: '', step: 'salience', userId: 'u2', runHash: 'h'})
CREATE (theirs:Statement:Fact {id: 'st-u2', userId: 'u2', conversationId: 'c9', text: 'theirs'}) CREATE (theirs)-[:EXTRACTED_FROM]->(o9)
"""


async def seeded(store: Any) -> Memory:
    memory = await make(store)
    await turns(memory, "u1", "c1", "Ana at Acme with Bo", "Ana again", "Ana once more")
    await memory.remember(Scope("u1", conversation_id="c1"),
                          [{"id": "c1-3", "role": "system", "content": "Be brief. Be kind.", "created_at": T0 + timedelta(hours=3)}])
    await turns(memory, "u1", "c2", "Ana in the second conversation")
    await turns(memory, "u2", "c9", "another user's turn")
    fact = await memory.long_term.add_fact(Scope("u1", conversation_id="c1"), "the user", "LIKES", "tea")
    await store.write(SEED, {"t0": T0 - timedelta(days=1), "t1": T0 + timedelta(hours=1)})
    memory.fact_id = fact.id  # type: ignore[attr-defined]
    return memory


async def test_statements_entities_relations_retention_and_cursors(store):
    memory = await seeded(store)
    await store.write(
        "MATCH (s:Statement) WHERE s.id IN ['st-both', 'st-only'] "
        "SET s.identifier=s.id, s.space='user:u1', s.rev='current' "
        "CREATE (s)-[:EARLIER_REVISION]->(:MemoryRevision {id:s.id+'-old', identifier:s.id, rev:'old'})", {})
    before_u2 = await dump(store)
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-1") is True
    assert await store.read("MATCH (t:Tombstone) RETURN t.identifier AS id, t.rev AS rev ORDER BY id", {}) == [
        {"id": "st-both", "rev": "old"}, {"id": "st-only", "rev": None}]

    statements = await ids_of(store, "MATCH (s:Statement) RETURN s.id AS id")
    assert "st-only" not in statements and "pf-only" not in statements  # drawn only from the message
    assert set(statements) == {"st-both", "st-explicit", "st-early", "st-u2", "rule-only", "rule-two", memory.fact_id}
    assert await one(store, "MATCH (:Statement {id: 'st-both'})-[r:EXTRACTED_FROM]->(m) RETURN collect(m.id) AS v") == ["c1-2"]
    # Entities stay (ADR 0078), recounted; the relations lose the id from sourceMessages.
    counts = {r["id"]: r["n"] for r in await store.read("MATCH (e:Entity) RETURN e.id AS id, e.mentionCount AS n", {})}
    assert counts == {"ana": 2, "bo": 0}
    sources = {r["id"]: r["s"] for r in await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id AS id, r.sourceMessages AS s", {})}
    assert sources == {"r1": ["c1-2"], "r2": []}
    # The statement the deleted one closed is current again, and its superseded state is given back.
    early = (await store.read("MATCH (s:Statement {id: 'st-early'}) RETURN s.validUntil AS until, s.retention AS state", {}))[0]
    assert early == {"until": None, "state": None}
    # Cursors at or past the message count one fewer; the one before it is unchanged.
    cursors = {r["id"]: r["n"] for r in await store.read(
        "MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'stage:' RETURN p.id AS id, p.throughCount AS n", {})}
    assert cursors == {"stage:distill:c1": 2, "stage:extract:c1": 1}
    through = await one(store, Q.MESSAGES_THROUGH_COUNT.replace("RETURN count(m) AS n", "RETURN count(m) AS v"),
                        conversationId="c1", throughIndex=2, throughId="c1-2")
    assert through == cursors["stage:distill:c1"]
    # The user's analysis records go; another user's stay, as does everything of u2.
    assert await ids_of(store, "MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' RETURN p.id AS id") == [
        "analysis:salience:u2"]
    after = await dump(store)
    theirs = [n for n in before_u2["nodes"] if n["props"].get("userId") == "u2" and "PipelineMeta" not in n["labels"]]
    assert theirs and all(n in after["nodes"] for n in theirs)


async def test_rules_and_summaries_drawn_only_from_a_system_message(store):
    memory = await seeded(store)
    assert await memory.short_term.delete_message(Scope("u1"), "c1-3") is True  # a user scope reaches it too
    assert await one(store, "MATCH (c:Conversation {id: 'c1'}) RETURN c.summaryInputs AS v") == 1
    statements = await ids_of(store, "MATCH (s:Statement) RETURN s.id AS id")
    assert "rule-only" not in statements and "rule-two" in statements
    assert await one(store, "MATCH (:Statement {id: 'rule-two'})-[:GROUNDED_IN]->(m) RETURN collect(m.id) AS v") == ["c2-0"]
    observations = {r["id"]: r["s"] for r in await store.read(
        "MATCH (o:Observation) RETURN o.id AS id, o.sourceMsgIds AS s", {})}
    assert observations == {"obs-many": ["c1-0", "c1-1", "c1-2"]}
    reflections = {r["id"]: (r["s"], r["u"]) for r in await store.read(
        "MATCH (r:Reflection) RETURN r.id AS id, r.sourceObsIds AS s, r.sourceIds AS u", {})}
    assert reflections == {"refl-both": (["obs-many"], None), "period-both": (None, ["obs-many"])}
    assert await one(store, "MATCH (:Reflection {id: 'period-both'})-[:GROUNDED_IN]->(x) RETURN collect(x.id) AS v") == [
        "obs-many"]


@pytest.mark.parametrize("period", [False, True])
async def test_delete_reselects_reflections_written_after_its_audit_read(store, monkeypatch, period):
    from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
    from neo4j_agent_memory.keys import mint
    from neo4j_agent_memory.stores.base import write_guarded

    memory = await seeded(store)
    read = store.read
    late = False

    async def add_reflection(query, params):
        nonlocal late
        rows = await read(query, params)
        audit = Q.DELETE_MESSAGE_USER_REFLECTIONS if period else Q.DELETE_MESSAGE_REFLECTIONS
        if query == audit and not late:
            late = True
            props = {"content": "only from the deleted message", "sourceObsIds": ["obs-only"]}
            write_params = {
                **mint("summarize", "test", "test"), "conversationId": "c1", "reflectionId": "late-reflection",
                "props": props, "now": T0,
            }
            if period:
                version = (await read(Q.REFLECTION_INPUT_VERSION, {"conversationId": "c1"}))[0]
                props.update(kind="period", userId="u1", sourceIds=["obs-only"])
                await write_guarded(store, [(Q.USER_REFLECTION_SOURCE_GUARD, {
                    "summaryVersions": [{"conversationId": "c1", "version": version["version"], "sliceId": version["slice"]}],
                })], [(Q.USER_REFLECTION_WRITE, write_params), (Q.USER_REFLECTION_GROUNDED_IN_OBSERVATIONS, {
                    "reflectionId": "late-reflection", "userId": "u1", "sourceIds": ["obs-only"],
                })], reasons=WRITE_GUARD_REASONS)
            else:
                await store.write(Q.REFLECTION_WRITE, write_params)
        return rows

    monkeypatch.setattr(store, "read", add_reflection)
    assert await memory.short_term.delete_message(Scope("u1"), "c1-3")
    assert late
    assert not await read("MATCH (r:Reflection {id:'late-reflection'}) RETURN r.id AS id", {})


async def test_an_observation_of_several_messages_stays_without_the_id(store):
    memory = await seeded(store)
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-0") is True
    found = await one(store, "MATCH (o:Observation {id: 'obs-many'}) RETURN o.sourceMsgIds AS v")
    assert found == ["c1-1", "c1-2"]
    assert await ids_of(store, "MATCH (r:Reflection) RETURN r.id AS id") == [
        "period-both", "period-only", "recurring-only", "refl-both", "refl-only"]


async def test_a_deletion_then_a_message_behind_the_cursor_is_noticed(store):
    from neo4j_agent_memory.write import runner
    from test_write_runner import make as runner_make, probe, turns as runner_turns

    memory = await runner_make(store)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, runner_turns(4))
    await runner.flush(memory, [probe()])
    assert await memory.short_term.delete_message(scope, "turn-001")
    [cursor] = await store.read("MATCH (p:PipelineMeta {id: 'stage:probe:c1'}) RETURN p.throughCount AS n", {})
    assert cursor["n"] == 3
    await store.write(
        "MATCH (c:Conversation {id: 'c1'}) CREATE (m:Message {id: 'late', conversationId: 'c1', userId: 'u1', "
        "role: 'user', content: 'a late arrival', index: 1, createdAt: $t}) CREATE (c)-[:HAS_MESSAGE]->(m)", {"t": T0})
    result = await runner.flush(memory, [probe()])
    assert any("arrived behind the probe cursor" in note for note in result.stage("probe").notes)


# --- With the write stages on ----------------------------------------------------------------


async def test_with_every_stage_on_what_the_flush_wrote(store):
    from test_write_read_integration import everything

    memory, _, ids = await everything(store)
    target = (await store.read("MATCH (m:Message {conversationId: 'c2', content: 'Dmitri moved to Porto'}) "
                               "RETURN m.id AS id", {}))[0]["id"]
    drawn = await ids_of(store, "MATCH (s:Statement)-[:EXTRACTED_FROM]->(:Message {id: $m}) "
                                "WHERE NOT EXISTS { MATCH (s)-[:EXTRACTED_FROM]->(y:Message) WHERE y.id <> $m } RETURN s.id AS id",
                         m=target)
    assert drawn, "the stub distiller wrote nothing from the message"
    kept = await ids_of(store, "MATCH (s:Statement) WHERE NOT s.id IN $d RETURN s.id AS id", d=drawn)
    skills = await ids_of(store, "MATCH (sk:Skill) RETURN sk.id AS id")
    entities = await ids_of(store, "MATCH (e:Entity) RETURN e.id AS id")
    off = Memory(store, config=BASE)  # every value off: the same list
    assert await off.short_term.delete_message(Scope("u1", conversation_id="c2"), target) is True
    assert await ids_of(store, "MATCH (s:Statement) RETURN s.id AS id") == kept
    assert await ids_of(store, "MATCH (e:Entity) RETURN e.id AS id") == entities
    assert await ids_of(store, "MATCH (sk:Skill) RETURN sk.id AS id") == skills  # learn draws on traces
    dmitri = await one(store, "MATCH (e:Entity {id: $e}) RETURN e.mentionCount AS v", e=ids["Dmitri"])
    expected = await one(store, "MATCH (m:Message)-[:MENTIONS]->(e:Entity {id: $e}) RETURN count(DISTINCT m) AS v",
                         e=ids["Dmitri"])
    assert dmitri == expected
    for row in await store.read("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'stage:' AND p.conversationId = 'c2' "
                                "AND p.throughIndex IS NOT NULL RETURN p.throughIndex AS i, p.throughId AS t, "
                                "p.throughCount AS n", {}):
        n = (await store.read(Q.MESSAGES_THROUGH_COUNT, {"conversationId": "c2", "throughIndex": row["i"],
                                                         "throughId": row["t"]}))[0]["n"]
        assert row["n"] == n, row
    assert await one(store, "MATCH (o:Observation) WHERE $m IN coalesce(o.sourceMsgIds, []) RETURN count(o) AS v",
                     m=target) == 0
    assert await one(store, "MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' AND p.userId = 'u1' "
                            "RETURN count(p) AS v") == 0
    result = await memory.flush()  # the stages carry on from the corrected cursors
    assert result.complete, result


async def test_a_read_only_memory_refuses_before_reading(store):
    from neo4j_agent_memory import ReadOnlyError

    memory = await make(store)
    await turns(memory, "u1", "c1", "first")
    recording = RecordingStore(store)
    reader = Memory(recording, config=BASE, read_only=True)
    with pytest.raises(ReadOnlyError):
        await reader.short_term.delete_message(Scope("u1"), "c1-0")
    assert recording.calls == []
