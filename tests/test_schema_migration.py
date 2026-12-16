"""Upgrade and recovery scenarios for schema version 2 on both backends."""

from __future__ import annotations


import pytest

from conftest import DIM, axis
from neo4j_agent_memory import Memory, ReadOnlyError, SchemaError, Scope, UpgradeRequiredError, keys, migrate, setup
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import alias_id
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import RelateStore
from support.recording import RecordingStore, dump
from support.schema_stores import (
    ADDED,
    KEY_CONSTRAINTS,
    REPLACED,
    aliases,
    contents,
    make_version_1_store,
    provision_like_nams,
    record,
    schema_snapshot,
)

CURRENT_RECORD = {"schemaVersion": 2, "schemaDraft": None, "embeddingModel": "test-embedder", "embeddingDimensions": DIM}


class _FailOnConstraint:
    """Wraps a store so that its `nth` CREATE CONSTRAINT fails, as if the process died part way
    through the step's DDL: some indexes dropped, some constraints made, the aliases backfilled."""

    def __init__(self, inner, nth: int) -> None:
        self._inner, self._left = inner, nth

    async def read(self, cypher, params):
        return await self._inner.read(cypher, params)

    async def write(self, cypher, params):
        if cypher.startswith("CREATE CONSTRAINT"):
            self._left -= 1
            if self._left == 0:
                raise RuntimeError("interrupted")
        await self._inner.write(cypher, params)

    async def write_batch(self, ops):
        await self._inner.write_batch(ops)

    async def close(self):
        await self._inner.close()


class _InterruptAt(_FailOnConstraint):
    """Stop after a particular write has reached the engine."""

    def __init__(self, store, fragment):
        self._inner = store
        self._fragment = fragment

    async def write(self, cypher, params):
        await self._inner.write(cypher, params)
        if self._fragment in cypher:
            raise RuntimeError("interrupted")



async def test_migrate_brings_a_version_1_store_to_version_2_and_keeps_every_row(store, config):
    await make_version_1_store(store)
    before = await contents(store)
    with pytest.raises(UpgradeRequiredError, match=r"schema version 1") as raised:
        await setup(store, config)
    assert "migrate()" in raised.value.required

    status = await migrate(store, config)

    assert (status.version, status.action, len(status.applied)) == (2, "migrated", 1)
    assert await record(store) == CURRENT_RECORD
    before.nodes["PipelineMeta"] += 1  # store origin
    assert await contents(store) == before
    # Each alias's id is keys.alias_id(entityId, norm); its userId is that of the entity its entityId
    # names, linked or not (robbie), and none when that entity is shared (acme corp) or gone (ghost).
    assert await aliases(store) == [("acme corp", "23308cdc-7f15-53a1-9468-1436b41fa8d8", None),
                                    ("bob", "8c88264e-f0eb-5517-887e-ed13b1fab929", "u1"),
                                    ("ghost", "d0716275-0181-5887-9c49-8d1754f11d6a", None),
                                    ("robbie", "2d2165e0-dcc3-58cf-a3f5-ed81845e9938", "u1")]
    snapshot = await schema_snapshot(store)
    assert KEY_CONSTRAINTS <= set(snapshot["constraints"])
    indexes = {name for name, _ in snapshot["indexes"]}
    assert ADDED <= indexes and not REPLACED & indexes
    assert (await setup(store, config)).action == "verified"
    again = await migrate(store, config)
    assert (again.action, again.applied) == ("current", ())
    # A key now refuses a second node.
    with pytest.raises(Exception, match=r"(?i)toolcall_id|already exists"):
        await store.write("CREATE (:ToolCall {id: 'tc1'})", {})


async def test_migrate_refuses_duplicate_keys_with_a_report_and_changes_nothing(store, config):
    await make_version_1_store(store)
    await store.write("CREATE (:Message {id: 'm1', conversationId: 'c1', content: 'a second m1'}), "
                      "(:Tool {toolName: 'calc'}), (:Tool {toolName: 'calc'}) "
                      "WITH 1 AS one MATCH (e:Entity {id: 'e1'}) "
                      "CREATE (:Alias {norm: 'bob', entityId: 'e1'})-[:ALIAS_OF]->(e)",
                      {})
    # Hosted writes made after the first upgrade must also stay untouched.
    await store.write("CREATE (:Conversation {id:'common', userId:''})", {})
    before = (await schema_snapshot(store), await dump(store))

    with pytest.raises(SchemaError) as raised:
        await migrate(store, config)

    message = str(raised.value)
    assert "Message.id: 1 value(s) held by 2 nodes" in message
    assert "Tool.toolName: 1 value(s) held by 3 nodes" in message
    assert "Alias.id (as the step would derive it): 1 value(s) held by 2 nodes" in message
    assert "Conversation" not in message and "schema version 1" in message
    assert (await schema_snapshot(store), await dump(store)) == before

    await store.write("MATCH (m:Message {content: 'a second m1'}) DETACH DELETE m", {})
    await store.write("MATCH (t:Tool {toolName: 'calc'}) WHERE NOT (t)<-[:INSTANCE_OF]-() DETACH DELETE t", {})
    await store.write("MATCH (a:Alias {norm: 'bob'}) WITH a LIMIT 1 DETACH DELETE a", {})
    assert (await migrate(store, config)).action == "migrated"


@pytest.mark.parametrize("held, linked, expected", [
    (None, True, "u1"),     # its entity exists: the entity's userId
    ("u7", True, "u1"),     # its entity exists: the entity's userId, replacing the alias's
    ("u7", False, "u7"),    # its entity is gone: the userId it holds is kept
    (None, False, None),    # its entity is gone and it holds none: none
])
async def test_the_backfill_never_drops_a_userid_it_cannot_justify(store, config, held, linked, expected):
    """Where the entity an alias's entityId names exists, the alias takes that entity's userId (ADR
    0250); where it is gone, the alias keeps the userId it held, so its user's forget still reaches it."""
    await make_version_1_store(store)
    entity = "e1" if linked else "e-missing"
    await store.write("CREATE (a:Alias {norm: 'checked', entityId: $entity}) SET a.userId = $held",
                      {"entity": entity, "held": held})
    await migrate(store, config)
    rows = await store.read("MATCH (a:Alias {norm: 'checked'}) RETURN a.id AS id, a.userId AS userId", {})
    assert rows == [{"id": alias_id(entity, "checked"), "userId": expected}]


@pytest.mark.parametrize("planted, reported", [
    ("CREATE (:Alias {norm:'no owner'}), (:Alias {entityId:'no name'})",
     "Alias: 2 alias(es) whose entityId or norm is not a string"),
    ("CREATE (:Alias {norm: 5, entityId: 'e1'}), (:Alias {norm: 'x', entityId: ['e1', 'e2']})",
     "Alias: 2 alias(es) whose entityId or norm is not a string"),
    # Two pairs whose parts join to the same text derive one id (keys.derived_id joins with U+001F).
    ("CREATE (:Alias {norm: 'a\u001fb', entityId: 'e1'}), (:Alias {norm: 'b', entityId: 'e1\u001fa'})",
     "Alias.id (as the step would derive it): 1 value(s) held by 2 nodes"),
    # An alias already holding the id the backfill would give another.
    ("CREATE (:Alias {norm: 'bob', entityId: 'e1', id: '8c88264e-f0eb-5517-887e-ed13b1fab929'})",
     "Alias.id (as the step would derive it): 1 value(s) held by 2 nodes"),
])
async def test_migrate_refuses_aliases_it_could_not_key_and_changes_nothing(store, config, planted, reported):
    """The step's check finds, before any change, an alias part that is not a string, and an id the
    backfill would give to more than one alias: it refuses with the report, as for duplicates."""
    await make_version_1_store(store)
    await store.write(planted, {})
    before = (await schema_snapshot(store), await contents(store), await aliases(store))
    with pytest.raises(SchemaError) as raised:
        await migrate(store, config)
    assert reported in str(raised.value) and "schema version 1" in str(raised.value)
    assert (await schema_snapshot(store), await contents(store), await aliases(store)) == before


@pytest.mark.parametrize("nth", [1, 4, 16])
async def test_an_interrupted_step_is_finished_by_migrate(store, config, nth):
    """Interrupted at the first, the fourth and the last (alias_id) constraint, the store stays at
    version 1, refused by setup(), with the constraints before it made and their indexes dropped."""
    await make_version_1_store(store)
    with pytest.raises(RuntimeError, match="interrupted"):
        await migrate(_FailOnConstraint(store, nth), config)
    half = await schema_snapshot(store)
    assert half["meta"][0]["schemaVersion"] == 1
    made = [c.name for c in v2.KEY_CONSTRAINT_OBJECTS[:nth - 1]]
    assert set(made) <= set(half["constraints"]) and v2.KEY_CONSTRAINT_OBJECTS[nth - 1].name not in half["constraints"]
    with pytest.raises(UpgradeRequiredError, match="schema version 1"):
        await setup(store, config)

    status = await migrate(store, config)

    assert (status.version, status.action) == (2, "migrated")
    assert await record(store) == CURRENT_RECORD
    assert KEY_CONSTRAINTS <= set((await schema_snapshot(store))["constraints"])
    assert (await setup(store, config)).action == "verified"


async def test_level_keys_preserve_identity_and_suffixes_across_writes_and_restore(store, config, tmp_path, monkeypatch):
    await make_version_1_store(store)
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 1)
    await store.write(
        "CREATE (:Entity {id:'qualified', name:'Robert', type:'person', userId:'u1', "
        "key:'u1|person|robert|@c=c%7C1|email=a%25b'}), "
        "(:Entity {id:'other',name:'Robert',type:'person',userId:'p:u1',key:'p:u1|person|robert'})", {})
    await migrate(store, config.with_values({"long_term.allowed_relations": ("VISITED",)}))
    assert "rel_visited_id" in (await schema_snapshot(store))["constraints"]
    query = "MATCH (e:Entity) RETURN e.id AS id, e.key AS k ORDER BY id"
    expected = [
        {"id": "e1", "k": "p:u1|person|robert"}, {"id": "e2", "k": "w:|organization|acme"},
        {"id": "other", "k": "p:p:u1|person|robert"},
        {"id": "qualified", "k": "p:u1|person|robert|@c=c%7C1|email=a%25b"},
    ]
    assert await store.read(query, {}) == expected
    path = tmp_path / "migrated.jsonl"
    await snapshot_graph(store, path)
    target = await RelateStore.open(tmp_path / "restored.rl")
    try:
        await setup(target, config)
        await restore_graph(target, path)
        await target.close()
        target = await RelateStore.open(tmp_path / "restored.rl")
        for backend in (store, target):
            memory = Memory(backend, config=config)
            await memory.setup()
            assert (await memory.long_term.add_entity(Scope("u1"), "Robert", "person")).id == "e1"
            assert (await memory.long_term.add_entity(Scope(""), "Acme", "organization")).id == "e2"
            assert await backend.read(query, {}) == expected
    finally:
        await target.close()


async def test_derived_entity_key_collision_is_a_read_only_refusal(store, config):
    await make_version_1_store(store)
    await store.write("CREATE (:Entity {id:'legacy',userId:'u1',type:'PERSON',name:'Robert'})", {})
    before = await dump(store), await schema_snapshot(store)
    with pytest.raises(SchemaError, match=r"Entity.key: 1 value\(s\) held by 2 nodes"):
        await migrate(store, config)
    assert (await dump(store), await schema_snapshot(store)) == before


@pytest.mark.parametrize("writer", ["explicit", "extraction", "graphrag"])
async def test_migrated_user_prefix_cannot_be_reused_as_another_users_internal_id(store, config, writer):
    from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode

    from neo4j_agent_memory.graphrag import MemoryKGWriter
    from neo4j_agent_memory.keys import derived_id, entity_key
    from write_fakes import ScriptedLLM, ent, extract_reply

    await make_version_1_store(store)
    old_key = entity_key(Scope("p:ann"), "location", "Lima")
    old_id = derived_id("entity", old_key)
    await store.write(
        "CREATE (:Entity {id:$id,key:$key,name:'Lima',type:'location',userId:'p:ann'})",
        {"id": old_id, "key": old_key})
    await migrate(store, config)
    llm = ScriptedLLM(extract_reply([ent("Lima", "location")]))
    memory = Memory(store, config=config.with_values({"extract.enabled": True}), llm=llm)
    await memory.setup()
    scope = Scope("ann")
    if writer == "explicit":
        await memory.long_term.add_entity(scope, "Lima", "location")
    elif writer == "extraction":
        visit = Scope("ann", "visit")
        await memory.remember(visit, [{"role": "user", "content": "We stayed in Lima."}])
        assert (await memory.flush(visit)).complete
    else:
        graph = Neo4jGraph(nodes=[Neo4jNode(id="city", label="Location", properties={"name": "Lima"})])
        await MemoryKGWriter(memory, scope).run(graph)
    rows = await store.read(
        "MATCH (e:Entity {name:'Lima'}) RETURN e.userId AS user, e.key AS key, e.id AS id ORDER BY user", {})
    assert rows == [
        {"user": "ann", "key": old_key, "id": derived_id("entity-v2", old_key)},
        {"user": "p:ann", "key": "p:" + old_key, "id": old_id},
    ]
    assert (await memory.long_term.add_entity(scope, "Lima", "location")).id == rows[0]["id"]
    assert (await memory.long_term.add_entity(Scope("p:ann"), "Lima", "location")).id == old_id


async def test_migration_assigns_every_memory_an_owner_and_searches_existing_vectors(store, config):
    class Probe:
        def embed_query(self, text):
            return axis(1)

    await make_version_1_store(store)
    for label in v2.MEMORY_LABELS:
        extra = ", key: row.key, type: 'city', name: 'Harbor', embedding: $vector" if label == "Entity" else ""
        await store.write(
            f"UNWIND $rows AS row CREATE (:{label} {{id:row.id, userId:row.user, saidAt:1{extra}}})", {
                "vector": axis(1),
                "rows": [
                    {"id": f"{label}-private", "key": "v|city|harbor", "user": "v"},
                    {"id": f"{label}-shared", "key": "|city|harbor", "user": None},
                ],
            })
    await migrate(store, config)
    [origin] = await store.read("MATCH (m:PipelineMeta {id:'store'}) RETURN m.origin AS origin", {})
    assert origin["origin"].startswith("store:")
    for label in v2.MEMORY_LABELS:
        rows = await store.read(f"MATCH (n:{label}) WHERE n.saidAt=1 RETURN properties(n) AS p ORDER BY n.id", {})
        assert [r["p"]["space"] for r in rows] == ["user:v", "org:"]
        for row in rows:
            p = row["p"]
            assert p["identifier"] and p["rev"] and p["revAt"] == 1
            assert not {"parentRevs", *v2.STAMP_PROPERTIES}.intersection(p)
    memory = Memory(store, embedder=Probe(), config=config)
    await memory.setup()
    for scope, expected in ((Scope("v"), "Entity-private"), (Scope(""), "Entity-shared")):
        result = await memory.search("unmatched", scope, kinds=["entity"])
        assert [hit.id for hit in result.hits] == [expected]


async def test_missing_conversation_id_blocks_verdict_conversion_before_writes(store, config):
    await make_version_1_store(store)
    await store.write("CREATE (:Conversation {judgedVerdict:'failed'}), (:Message)", {})
    before = await dump(store), await schema_snapshot(store)
    with pytest.raises(SchemaError) as error:
        # Stop a regression on its first attempt to create a keyless verdict.
        await migrate(_InterruptAt(store, "CREATE (v:Verdict"), config, convert_judgements=True)
    assert "Conversation: 1" in str(error.value) and "Message: 1" in str(error.value)
    assert (await dump(store), await schema_snapshot(store)) == before


@pytest.mark.parametrize("phase", [
    "ON CREATE SET m.origin", "SET n.space = coalesce", "n.identifier = coalesce",
    "SET e.key = row.key", "SET a.id = row.id", "SET r.id = a.id",
    "DROP INDEX idx_skill_embedding", "CREATE INDEX idx_conversation_agent_started", "CREATE (v:Verdict",
])
async def test_interrupted_migration_blocks_identity_use_and_resumes(store, config, tmp_path, phase):
    await make_version_1_store(store)
    await store.write(
        "MATCH (c:Conversation {id:'c1'}) SET c.judgedVerdict='succeeded', c.judgedScore=0.9, "
        "c.judgedReason='ok', c.judgedAt=datetime('2025-02-02T00:00:00Z')", {})
    with pytest.raises(RuntimeError, match="interrupted"):
        await migrate(_InterruptAt(store, phase), config, convert_judgements=True)
    assert (await record(store))["schemaVersion"] == 1
    origin = await v2.read_origin(store)
    assert origin
    query = ("MATCH (m) WHERE m.identifier IS NOT NULL "
             "RETURN m.id AS id, m.identifier AS identifier, m.rev AS rev")
    assigned = await store.read(query, {})
    before = await dump(store)
    memory = Memory(store, config=config)
    for call in (
        lambda: memory.setup(), lambda: memory.lookup(Scope("u1"), "pending"),
        lambda: memory.forget_memory(Scope("u1"), "pending", reason="error"),
        lambda: snapshot_graph(store, tmp_path / "half.jsonl"),
        lambda: memory.long_term.add_fact(Scope("u1"), "A", "is", "B"),
    ):
        with pytest.raises(UpgradeRequiredError, match="schema version 1"):
            await call()
    assert await dump(store) == before
    assert not (tmp_path / "half.jsonl").exists()

    await migrate(store, config, convert_judgements=True)
    assert await v2.read_origin(store) == origin
    after = await store.read(query, {})
    assert all(item in after for item in assigned)
    assert await store.read("MATCH (c:Conversation)-[:HAS_VERDICT]->(v:Verdict) "
                            "RETURN c.id AS id, v.source AS source, v.value AS value, "
                            "v.rationale AS rationale, v.score AS score, v.createdAt=c.judgedAt AS same", {}) == [
        {"id": "c1", "source": "judge", "value": "success", "rationale": "ok", "score": 0.9, "same": True}]
    assert (await setup(store, config)).action == "verified"


async def test_migration_leaves_legacy_judgements_alone_unless_requested(store, config):
    await make_version_1_store(store)
    await store.write("MATCH (c:Conversation {id:'c1'}) SET c.judgedVerdict='failed'", {})
    await migrate(store, config)
    assert not await store.read("MATCH (n:Verdict) RETURN n.id AS id", {})
    assert await store.read("MATCH (c:Conversation {id:'c1'}) RETURN c.judgedVerdict AS value", {}) == [{"value": "failed"}]


async def test_a_store_nams_provisioned_reaches_version_2_and_nams_ddl_then_changes_nothing(store, config):
    """ADR 0252's hosted-service store: migrate() runs both steps; NAMS's aliases get their keys; and
    NAMS's own DDL, run again afterwards (`IF NOT EXISTS`), creates nothing on either engine."""
    await provision_like_nams(store)
    await store.write("CREATE (e:Entity {id: 'e-nams', name: 'Grace', type:'Person', userId: 'alice'}) "
                      "CREATE (:Alias {norm: 'grace', entityId: 'e-nams'})-[:ALIAS_OF]->(e)", {})

    status = await migrate(store, config)

    assert (status.version, status.action, len(status.applied)) == (2, "migrated", 2)
    assert await record(store) == CURRENT_RECORD
    assert await aliases(store) == [("grace", "2eecb252-9bfc-5c11-bbfa-c44c497d2b3a", "alice")]
    after = await schema_snapshot(store)
    assert KEY_CONSTRAINTS <= set(after["constraints"]) and not REPLACED & {name for name, _ in after["indexes"]}
    for statement in v1.nams_statements(DIM):
        await store.write(statement, {})
    assert await schema_snapshot(store) == after
    assert await store.read("MATCH (e:Entity) RETURN e.key AS key ORDER BY key", {}) == [
        {"key": "p:alice|person|grace"}, {"key": "w:|organization|acme"}]
    assert (await setup(store, config)).action == "verified"


async def test_migrate_repairs_hosted_writes_made_at_version_1(store, config, monkeypatch):
    """NAMS can keep writing empty shared owners and ownerless messages after the first upgrade."""
    class Probe:
        def embed_query(self, text):
            return axis(0)

    await make_version_1_store(store)
    await store.write(
        "MATCH (c:Conversation {id:'c1'}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id:'personal', conversationId:'c1', role:'user', "
        "content:'checkpoint', embedding:$vector}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id:'personal-empty', conversationId:'c1', role:'user', "
        "content:'checkpoint', userId:'', embedding:$vector}) "
        "CREATE (s:Conversation {id:'common', userId:''}) "
        "CREATE (s)-[:HAS_MESSAGE]->(:Message {id:'public', conversationId:'common', role:'user', "
        "content:'checkpoint', userId:'', embedding:$vector}) "
        "CREATE (s)-[:HAS_TRACE]->(:ReasoningTrace {id:'common-trace', conversationId:'common', userId:''}) "
        "CREATE (:Entity {id:'common-entity', name:'Harbor', type:'city', userId:''})", {"vector": axis(0)})
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 1)
    await migrate(store, config)
    memory = Memory(store, embedder=Probe(), config=config)
    await memory.setup()
    # With agents off, both search legs rely on the message's own userId.
    for user, expected in (("", {"public"}), ("u1", {"personal", "personal-empty"}), ("u2", set())):
        result = await memory.search("checkpoint", Scope(user), kinds=["message"])
        assert {h.id for h in result.hits} == expected
        assert all(set(h.legs) == {"fulltext", "vector"} for h in result.hits)

    assert await store.read(
        "MATCH (n) WHERE n.id IN ['common','common-entity','common-trace','public'] "
        "RETURN n.space AS space, n.userId AS user, count(n) AS total", {}) == [
            {"space": "org:", "user": None, "total": 4}]
    assert await store.read(
        "MATCH (e:Entity {id:'common-entity'}) RETURN e.key AS key", {}) == [{"key": "w:|city|harbor"}]
    assert await store.read(
        "MATCH (m:Message {conversationId:'c1'}) RETURN m.space AS space, m.userId AS user, count(m) AS total",
        {}) == [{"space": "user:u1", "user": "u1", "total": 4}]


async def test_upgrade_backfills_relationship_keys_used_by_writers(store, config):
    await make_version_1_store(store)
    await store.write(
        "MATCH (m:Message {id:'m1'}) CREATE (s:Statement:Fact {id:'f1',userId:'u1'}) "
        "CREATE (s)-[:GROUNDED_IN {role:'evidence'}]->(m) "
        "CREATE (s)-[:GROUNDED_IN {role:'source'}]->(m)", {})
    await migrate(store, config)
    assert await store.read("MATCH ()-[r:THROUGH]->() RETURN r.id AS id", {}) == [{"id": "p1:0"}]
    query = "MATCH ()-[g:GROUNDED_IN]->() RETURN g.role AS role, g.id AS id ORDER BY role"
    before = await store.read(query, {})
    assert len(before) == 2 and before[0]["id"] and before[1]["id"] and before[0]["id"] != before[1]["id"]
    await store.write(Q.STATEMENT_GROUNDING_TO_MESSAGE, {
        "links": [{"sourceId": "f1", "targetId": "m1", "props": {"role": "source"}}],
    })
    assert await store.read(query, {}) == before


async def test_upgrade_checks_existing_and_prospective_relationship_keys_before_any_changes(store, config):
    await make_version_1_store(store)
    await store.write(
        "MATCH (p:EntityPath {id:'p1'}), (a:Entity {id:'e1'}), (b:Entity {id:'e2'}) "
        "CREATE (p)-[:THROUGH {position:0}]->(b) "
        "CREATE (a)-[:GROUNDED_IN {role:'x'}]->(b), (a)-[:GROUNDED_IN {role:'x'}]->(b) "
        "CREATE (a)-[:RELATED_TO {id:'dup'}]->(b), (b)-[:RELATED_TO {id:'dup'}]->(a) "
        "CREATE (a)-[:VISITED {id:'custom'}]->(b), (b)-[:VISITED {id:'custom'}]->(a)", {})
    before = (await schema_snapshot(store), await dump(store))
    with pytest.raises(SchemaError) as error:
        await migrate(store, config.with_values({"long_term.allowed_relations": ("VISITED",)}))
    for kind in ("THROUGH", "GROUNDED_IN", "RELATED_TO", "VISITED"):
        assert f"{kind}.id: 1 value(s) held by 2 relationships" in str(error.value)
    assert (await schema_snapshot(store), await dump(store)) == before


async def test_a_nams_store_with_duplicate_ids_stops_at_version_1_with_the_report(store, config):
    await provision_like_nams(store)
    await store.write("CREATE (:Message {id: 'm-bob-0', conversationId: 'conv-bob', content: 'again'})", {})
    with pytest.raises(SchemaError, match=r"Message\.id: 1 value\(s\) held by 2 nodes"):
        await migrate(store, config)
    assert (await record(store))["schemaVersion"] == 1
    with pytest.raises(UpgradeRequiredError, match="schema version 1"):
        await setup(store, config)


async def test_migration_assigns_each_memory_an_identity_in_batches(store, config, monkeypatch):
    await make_version_1_store(store)
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 2)
    await store.write(
        "UNWIND range(1, 5) AS i CREATE (:Statement:Fact {id: toString(i), text: 'a', saidAt: i})", {}
    )
    await store.write(
        "MATCH (sk:Skill {id:'sk1'}) SET sk.latestVersionId = 'current' "
        "CREATE (sk)-[:HAS_VERSION]->(v:SkillVersion {id:'current'})-[:SUPERSEDES]->(p:SkillVersion {id:'early'}) "
        "CREATE (sk)-[:HAS_VERSION]->(p) CREATE (:Observation {id:'o', createdAt: 1, updatedAt: 2})", {}
    )
    await migrate(store, config)
    seen = set()
    for label in v2.MEMORY_LABELS:
        rows = await store.read(f"MATCH (n:{label}) RETURN n.identifier AS identifier, n.rev AS rev, n.revAt AS at, "
                                "coalesce(n.updatedAt, n.createdAt, n.saidAt) AS expected", {})
        assert rows
        for row in rows:
            assert row["identifier"] and row["identifier"] not in seen and row["rev"]
            assert row["at"] == row["expected"]
            seen.add(row["identifier"])
    (versions,) = await store.read(
        "MATCH (sk:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:SUPERSEDES]->(p:SkillVersion) "
        "RETURN sk.rev AS skill, v.rev AS current, v.parentRevs AS parents, p.rev AS early", {}
    )
    assert versions["skill"] == versions["current"] and versions["parents"] == [versions["early"]]
    origin = await v2.read_origin(store)
    assert origin.startswith("store:")
    assert (await migrate(store, config)).action == "current"
    assert await v2.read_origin(store) == origin


async def test_migration_retires_skill_namespaces_in_batches(store, config, caplog, monkeypatch):
    await make_version_1_store(store)
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 1)
    await store.write(
        "CREATE (:Skill {id:'personal', userId:'alice', namespace:'private', status:'published', "
        "name:'Itinerary', description:'Check travel dates', publishedVersionId:'v1'}), "
        "(:Skill {id:'draft', userId:'alice', namespace:'work', status:'draft', name:'Itinerary'}), "
        "(:SkillVersion {id:'v1'})-[:HAS_STEP]->(:SkillStep {id:'step', position:1, name:'Confirm dates'})", {})
    assert dict((await schema_snapshot(store))["vector_properties"])["idx_skill_embedding"] == ("embedding", "namespace")

    await migrate(store, config)
    assert dict((await schema_snapshot(store))["vector_properties"])["idx_skill_embedding"] == ("embedding", "space")
    assert not await store.read("MATCH (s:Skill) WHERE s.namespace IS NOT NULL RETURN s.id", {})
    assert sorted(m for m in caplog.messages if "Skill.namespace" in m) == [
        "Retired Skill.namespace for id='draft' userId='alice' namespace='work'",
        "Retired Skill.namespace for id='personal' userId='alice' namespace='private'",
    ]
    memory = Memory(store, config=config)
    own = await memory.recall_procedures("Itinerary", Scope("alice", "another"))
    assert own.sections[0].lines[0].sources == ("personal", "v1")
    assert not (await memory.recall_procedures("Itinerary", Scope("bob"))).sections


async def test_space_backfill_uses_the_owner_of_runs_and_skill_children(store, config, monkeypatch):
    await make_version_1_store(store)
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 1)
    await store.write(
        "MATCH (sk:Skill {id: 'sk1'}), (c:Conversation {id: 'c1'}) "
        "CREATE (sk)-[:HAS_VERSION]->(v:SkillVersion {id: 'vv'})-[:HAS_STEP]->(:SkillStep {id: 'ss'}) "
        "CREATE (v)-[:HAS_COMPONENT]->(:SkillComponent {id: 'sc'}) "
        "CREATE (c)-[:HAS_OBSERVATION]->(:Observation {id: 'o1'}) "
        "CREATE (:Statement:Fact {id: 'ff', userId: 'u1'})", {}
    )
    await migrate(store, config)
    for label in v2.SPACE_LABELS:
        rows = await store.read(f"MATCH (n:{label}) RETURN n.id AS id, n.space AS space, n.userId AS userId", {})
        assert rows
        for row in rows:
            shared = label in ("Entity", "Alias") and row["userId"] is None
            assert row["space"] == ("org:" if shared else "user:u1"), (label, row)
    assert {"space", "teamId", "boundUserId", "agentId"} <= set(v2.ADDED_PROPERTIES["Statement"])


async def test_resume_review_item_ids_in_version_two(store, config, monkeypatch, tmp_path):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    for index in v2.REVIEW_INDEXES:
        await store.write(index.drop_statement(), {})
    pairs = [("z", "a"), ("b", "c"), ("d", "e"), ("g", "h")]
    ids = [keys.derived_id("same_as", a, b) for a, b in pairs]
    await store.write(
        "UNWIND $rows AS row "
        "CREATE (a:Entity {id:row.a, key:row.a, identifier:row.a, name:row.a, type:'place', space:row.space}) "
        "CREATE (b:Entity {id:row.b, key:row.b, identifier:row.b, name:row.b, type:'place', space:row.space}) "
        "CREATE (a)-[:SAME_AS {status:row.status, createdAt:$now}]->(b) "
        "SET a.userId=row.user, b.userId=row.user",
        {"now": memory._now(), "rows": [
            dict(a=a, b=b, status="rejected" if i == 2 else "pending",
                 space="user:u" if i == 3 else "org:", user="u" if i == 3 else None)
            for i, (a, b) in enumerate(pairs)]})
    reopened = RecordingStore(store)
    with pytest.raises(UpgradeRequiredError, match="SAME_AS"):
        await setup(reopened, config)
    with pytest.raises(UpgradeRequiredError, match="SAME_AS"):
        await Memory(reopened, config=memory.config).review.pending(Scope.workspace())
    reopened.read_only = True
    with pytest.raises(ReadOnlyError):
        await migrate(reopened, config)
    monkeypatch.setattr(v2, "BACKFILL_BATCH", 1)
    with pytest.raises(RuntimeError, match="interrupted"):
        await migrate(_InterruptAt(store, "SET r.itemId"), config)
    with pytest.raises(UpgradeRequiredError, match="SAME_AS"):
        await setup(store, config, read_only=True)
    filled = "MATCH ()-[r:SAME_AS]->() WHERE r.itemId IS NOT NULL RETURN r.itemId AS id ORDER BY id"
    assert await store.read(filled, {}) == [{"id": ids[1]}]
    status = await migrate(store, config)
    assert (status.version, status.action) == (2, "migrated")
    assert await store.read(filled, {}) == [{"id": i} for i in sorted(ids)]
    assert (await migrate(store, config)).action == "current"
    assert (await setup(store, config)).action == "verified"
    w = Scope.workspace()
    assert [p.id for p in await memory.review.pending(w)] == sorted(ids[:2])
    assert [p.id for p in await memory.review.history(w)] == ids[2:3]
    assert (await memory.review.decide(w, ids[0], "reject")).id == ids[0]
    personal = Memory(store, config=config)
    assert (await personal.review.decide(Scope("u"), ids[3], "reject")).id == ids[3]

    # Graph snapshots from before this change share the version 2 header.
    await store.write("MATCH ()-[r:SAME_AS]->() REMOVE r.itemId", {})
    snapshot = tmp_path / "pairs.jsonl"
    await snapshot_graph(store, snapshot)
    target = await RelateStore.open(tmp_path / "pairs.rl")
    try:
        await setup(target, config)
        await restore_graph(target, snapshot)
        assert await target.read(filled, {}) == [{"id": i} for i in sorted(ids)]
    finally:
        await target.close()


async def test_review_item_ids_from_version_one(store, config):
    await make_version_1_store(store)
    await store.write(
        "CREATE (:Entity {id:'z', name:'Zulu', type:'place'})-[:SAME_AS {status:'confirmed'}]->"
        "(:Entity {id:'a', name:'Alpha', type:'place'})", {})
    await migrate(store, config)
    assert await store.read("MATCH (:Entity {id:'z'})-[r:SAME_AS]->() RETURN r.itemId AS id", {}) == [
        {"id": keys.derived_id("same_as", "z", "a")}]


async def test_refuse_mismatched_review_item_before_backfill(store, config):
    await setup(store, config)
    await store.write(v2.REVIEW_INDEXES[0].drop_statement(), {})
    await store.write("CREATE (:Entity {id:'a'})-[:SAME_AS]->(b:Entity {id:'b'})"
                      "-[:SAME_AS {itemId:'bad'}]->(:Entity {id:'c'})", {})
    with pytest.raises(SchemaError, match="SAME_AS.itemId"):
        await migrate(store, config)
    assert await store.read("MATCH ()-[r:SAME_AS]->() RETURN count(r.itemId) AS n", {}) == [{"n": 1}]
