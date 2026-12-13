"""Schema version 2: its objects, the constraints and indexes it adds to version 1, the
step that migrates a version 1 store, and the draft rule, on both backends."""

from __future__ import annotations

import asyncio

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI, axis
from neo4j_agent_memory import Memory, ReadOnlyError, SchemaError, Scope, UpgradeRequiredError, migrate, setup
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import alias_id
from neo4j_agent_memory.schema import MIGRATIONS, v1, v2
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from support.recording import dump
from support.schema_stores import (
    contents, make_version_1_store, provision_like_nams, record, schema_snapshot, write_record,
)

CURRENT_RECORD = {"schemaVersion": 2, "schemaDraft": None, "embeddingModel": "test-embedder", "embeddingDimensions": DIM}
# NAMS's range indexes on a key, which version 2's constraints replace.
REPLACED = {"idx_conversation_id", "idx_message_id", "idx_reasoningtrace_id", "idx_agentstep_id", "idx_toolcall_id",
            "idx_observation_id", "idx_reflection_id", "idx_skill_id", "idx_skillversion_id", "idx_distillationrun_id",
            "idx_tool_toolname"}
KEY_CONSTRAINTS = {"conversation_id", "message_id", "reasoningtrace_id", "agentstep_id", "toolcall_id", "observation_id",
                   "reflection_id", "skill_id", "skillversion_id", "skillstep_id", "skillcomponent_id",
                   "distillationrun_id", "community_id", "entitypath_id", "tool_toolname", "alias_id"}
KEY_CONSTRAINTS |= {"journalentry_id", "proposal_id", "verdict_id", "runset_id", "includes_id", "ontology_id", "ontologyrevision_id"}
REPEATING = (*v1.NAMS_DEFAULT_ALLOWED_RELATIONS, "RELATED_TO", "THROUGH", "GROUNDED_IN")
KEY_CONSTRAINTS |= {f"rel_{kind.lower()}_id" for kind in REPEATING}
KEY_CONSTRAINTS |= {"tombstone_id", "withdrawal_id", "entitycontribution_id", "agent_id", "criteriarevision_id", "marker_id"}
KEY_CONSTRAINTS |= {"statement_identifier", "entity_identifier", "observation_identifier", "reflection_identifier",
                    "community_identifier", "skill_identifier", "memoryrevision_identifier_rev"}
ADDED = {"idx_conversation_agent_started", "idx_tombstone_identifier", "idx_community_user", "idx_entitypath_user",
         "idx_reflection_user", "idx_skill_user", "idx_entity_merged_into",
         "idx_alias_user", "idx_reasoningtrace_task_fulltext", "idx_conversation_space", "idx_reasoningtrace_space",
         "idx_message_space", "idx_statement_space", "idx_entity_space", "idx_reflection_space", "idx_community_space"}


# --- The declarations -------------------------------------------------------------------------


def test_version_2_keys_every_label_the_core_writes_and_the_tools_name():
    keys = {(key.label, key.properties) for key in v2.KEY_CONSTRAINT_OBJECTS}
    assert keys == {*((label, ("id",)) for label in (
        "Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall", "Observation", "Reflection", "Skill",
        "SkillVersion", "SkillStep", "SkillComponent", "DistillationRun", "Community", "EntityPath", "Alias",
        "Agent", "CriteriaRevision", "Marker", "EntityContribution", "Tombstone", "Withdrawal",
        "Verdict", "RunSet", "JournalEntry", "Proposal", "INCLUDES", "Ontology", "OntologyRevision", *REPEATING)),
        ("Tool", ("toolName",)), ("MemoryRevision", ("identifier", "rev")),
        *((label, ("identifier",)) for label in ("Statement", "Entity", "Observation", "Reflection", "Community", "Skill"))}
    assert {c.name for c in v2.KEY_CONSTRAINT_OBJECTS} == KEY_CONSTRAINTS


@pytest.mark.parametrize("draft, refused", [(18, True), (17, True), (True, True), (18.0, True), ("18", True), (None, False), (1, True)])
def test_only_a_store_without_a_draft_is_current(draft, refused):
    assert (v2.draft_refusal(2, draft) is not None) is refused
    assert v2.draft_refusal(1, draft) is None and v2.draft_refusal(3, draft) is None


def test_version_2_is_version_1_with_each_keys_index_replaced_and_sixteen_indexes_added():
    replaced = {o.name for objects in v2.REPLACED_INDEXES.values() for o in objects}
    assert replaced == REPLACED
    assert v2.DECLARED_INDEXES == (v1.DECLARED_INDEXES - REPLACED) | ADDED
    assert v2.DECLARED_CONSTRAINTS == v1.DECLARED_CONSTRAINTS | KEY_CONSTRAINTS
    statements = v2.fresh_store_statements(DIM)
    assert all(" IF NOT EXISTS " in s for s in statements)
    assert len(statements) == len(v1.fresh_store_statements(DIM)) - len(REPLACED) + len(KEY_CONSTRAINTS) + len(ADDED)


def test_the_step_drops_each_replaced_index_before_creating_its_constraint():
    statements = v2.upgrade_from_v1_statements(DIM)
    assert statements[:2] == (
        "DROP INDEX idx_conversation_id IF EXISTS",
        "CREATE CONSTRAINT conversation_id IF NOT EXISTS FOR (c:Conversation) REQUIRE c.id IS UNIQUE",
    )
    assert "CREATE CONSTRAINT alias_id IF NOT EXISTS FOR (a:Alias) REQUIRE a.id IS UNIQUE" in statements
    assert statements[-2:] == (
        "CREATE INDEX idx_alias_user IF NOT EXISTS FOR (a:Alias) ON (a.userId)",
        "CREATE FULLTEXT INDEX idx_reasoningtrace_task_fulltext IF NOT EXISTS FOR (rt:ReasoningTrace) ON EACH [rt.task]",
    )
    drops = [s.split()[2] for s in statements if s.startswith("DROP INDEX")]
    assert set(drops) == REPLACED | set(v2.SPACE_VECTORS) and all(s.startswith(("DROP INDEX", "CREATE ")) for s in statements)
    assert [m.source for m in MIGRATIONS] == [0, 1] and MIGRATIONS[-1].target == 2


# --- What each engine does ----------------------------------------------------------------------


async def test_a_uniqueness_constraint_over_duplicate_values_fails_and_creates_nothing(store):
    """What the step's check for duplicates guards against, on both engines: the constraint's
    statement fails and leaves no constraint (Relate: ConstraintCreationFailed; Neo4j: unable to
    create the constraint)."""
    try:
        await store.write("CREATE (:DuplicateProbe {id: 'a'}), (:DuplicateProbe {id: 'a'})", {})
        with pytest.raises(Exception, match=r"(?i)constraint"):
            await store.write("CREATE CONSTRAINT probe_dup IF NOT EXISTS FOR (n:DuplicateProbe) REQUIRE n.id IS UNIQUE", {})
        assert "probe_dup" not in (await schema_snapshot(store))["constraints"]
        assert (await store.read("MATCH (n:DuplicateProbe) RETURN count(n) AS n", {}))[0]["n"] == 2
    finally:
        await store.write("MATCH (n:DuplicateProbe) DELETE n", {})
        await store.write("DROP CONSTRAINT probe_dup IF EXISTS", {})


async def test_two_writers_creating_one_conversation_make_one_node(neo4j_store, config):
    """ADR 0242's reason on Neo4j: concurrent first writes into one new conversation, from two
    connections, leave one Conversation node."""
    await setup(neo4j_store, config)
    other = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    try:
        writers = [Memory(neo4j_store, config=config), Memory(other, config=config)]
        scope = Scope("u1", conversation_id="c-race")
        await asyncio.gather(*(writers[i % 2].remember(scope, [{"id": f"m{i}", "role": "user", "content": f"message {i}"}])
                               for i in range(8)))
    finally:
        await other.close()
    rows = await neo4j_store.read("MATCH (c:Conversation {id: 'c-race'}) RETURN count(c) AS n", {})
    assert rows == [{"n": 1}]
    assert (await neo4j_store.read("MATCH (m:Message {conversationId: 'c-race'}) RETURN count(m) AS n", {})) == [{"n": 8}]


BOB = {"id": "8c88264e-f0eb-5517-887e-ed13b1fab929", "norm": "bob"}
ROB = {"id": "4d1a7c39-0000-5000-8000-000000000001", "norm": "rob"}


async def write_aliases(store, rows, target="e1") -> None:
    await store.write(Q.RESOLVE_ALIASES_WRITE, {"userId": "u1", "conversationId": None, "targetId": target, "rows": rows})


async def test_an_alias_write_beside_aliases_another_writer_stored_for_the_pair_is_not_an_error(store, config):
    """The owner's decision of 2026-12-06: the alias write merges on the key, as conversations,
    messages and tools do. Two aliases a writer stored for one pair without an id (NAMS's shape) do
    not make it fail; every row of the statement is written, and theirs are left as they were."""
    await setup(store, config)
    await store.write("CREATE (e:Entity {id: 'e1', userId: 'u1', name: 'Robert'}) "
                      "CREATE (:Alias {norm: 'bob', entityId: 'e1'})-[:ALIAS_OF]->(e) "
                      "CREATE (:Alias {norm: 'bob', entityId: 'e1'})-[:ALIAS_OF]->(e)", {})
    await write_aliases(store, [BOB, ROB])
    await write_aliases(store, [BOB, ROB])  # again: nothing more
    assert await aliases(store) == [("bob", BOB["id"], "u1"), ("bob", None, None), ("bob", None, None),
                                    ("rob", ROB["id"], "u1")]
    linked = await store.read("MATCH (:Alias)-[r:ALIAS_OF]->(:Entity {id: 'e1'}) RETURN count(r) AS n", {})
    assert linked == [{"n": 4}]


async def test_concurrent_writers_of_one_new_alias_make_one_node_and_no_error(neo4j_store, config):
    """The same decision on Neo4j: six connections writing the same five new aliases at once, over
    ten rounds, raise nothing and leave one node per alias."""
    await setup(neo4j_store, config)
    await neo4j_store.write("CREATE (:Entity {id: 'e1', userId: 'u1', name: 'Robert'})", {})
    others = [Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE) for _ in range(5)]
    stores = [neo4j_store, *others]
    try:
        for round_ in range(10):
            rows = [{"id": f"alias-{round_}-{k}", "norm": f"n{round_}-{k}"} for k in range(5)]
            await asyncio.gather(*(write_aliases(stores[i % 6], rows) for i in range(12)))
    finally:
        for other in others:
            await other.close()
    counted = await neo4j_store.read("MATCH (a:Alias) RETURN count(a) AS n, count(DISTINCT a.id) AS ids", {})
    assert counted == [{"n": 50, "ids": 50}]


async def test_an_alias_a_hosted_service_writer_adds_without_a_user_is_found_and_forgotten(store, config):
    """A store at the current version into which a writer adds an alias as the hosted service does (no id, no
    userId): the resolver's lookup finds it, and forgetting the user removes it with the user's
    other aliases, and the alias holding the user's userId whose entity is gone; another user's
    and the shared scope's aliases stay."""
    await make_version_1_store(store)
    await migrate(store, config)
    await store.write("MATCH (e:Entity {id: 'e1'}) CREATE (:Alias {norm: 'rob', entityId: 'e1'})-[:ALIAS_OF]->(e) "
                      "CREATE (e9:Entity {id: 'e9', key: 'u9|person|robert', userId: 'u9', name: 'Robert', "
                      "normName: 'robert', type: 'person'}) "
                      "CREATE (:Alias {norm: 'rob', entityId: 'e9', userId: 'u9'})-[:ALIAS_OF]->(e9)", {})
    found = await store.read(Q.RESOLVE_ALIAS_CANDIDATES, {"userId": "u1", "conversationId": None, "norm": "rob",
                                                          "entityType": "person", "entityId": "e-other"})
    assert [row["id"] for row in found] == ["e1"]
    await store.write("MATCH (e:Entity {id: 'e1'}) CREATE (:Alias {norm: 'gone', entityId: 'e-gone', userId: 'u1'})", {})
    await Memory(store, config=config).forget(Scope("u1"))
    left = await store.read("MATCH (a:Alias) RETURN a.norm AS norm, a.entityId AS entity ORDER BY norm, entity", {})
    # u1's aliases (bob, robbie, rob, and gone, whose entity is gone) are removed; u9's and the
    # shared entity's stay, and so does ghost, which holds no user and reaches no entity.
    assert [(row["norm"], row["entity"]) for row in left] == [("acme corp", "e2"), ("ghost", "gone"), ("rob", "e9")]


def test_forget_removes_a_users_aliases_through_entities_then_by_userid_before_the_entities():
    """The order the recordings cannot see: the aliases of the user's entities go while those
    entities exist (after them, an alias without the user's userId would be left with no entity to
    reach it by), then the aliases holding the user's userId, then the entities."""
    for scope in (Scope("u1"), Scope("u1", conversation_id="c1")):
        statements = Q.forget_statements(scope)
        at = statements.index(Q.DELETE_SCOPE_ALIASES)
        assert statements[at:at + 3] == (Q.DELETE_SCOPE_ALIASES, Q.DELETE_USER_ALIASES, Q.DELETE_SCOPE_ENTITIES)


async def alias_norms(store) -> list[str]:
    return [row["norm"] for row in await store.read("MATCH (a:Alias) RETURN a.norm AS norm ORDER BY norm", {})]


async def test_forget_removes_every_alias_of_the_user_and_nothing_of_another_user_or_the_shared_scope(store, config):
    """Forgetting u1 removes an alias of u1's entity holding another userId, and one holding u1's
    userId whose entity is gone; forgetting a conversation removes no alias; forgetting the shared
    scope removes only the shared entity's alias, not an alias without a userId on another user's
    entity, nor one that holds no user and reaches no entity; another user's aliases stay."""
    await setup(store, config)
    await store.write(
        "CREATE (e1:Entity {id: 'e1', key: 'u1|person|a', userId: 'u1', name: 'A', normName: 'a', type: 'person'}) "
        "CREATE (:Alias {id: 'x1', norm: 'a1', entityId: 'e1', userId: 'u7'})-[:ALIAS_OF]->(e1) "
        "CREATE (:Alias {id: 'x2', norm: 'a2', entityId: 'gone', userId: 'u1'}) "
        "CREATE (e9:Entity {id: 'e9', key: 'u9|person|b', userId: 'u9', name: 'B', normName: 'b', type: 'person'}) "
        "CREATE (:Alias {norm: 'a9', entityId: 'e9'})-[:ALIAS_OF]->(e9) "
        "CREATE (:Alias {id: 'x9', norm: 'a9b', entityId: 'gone9', userId: 'u9'}) "
        "CREATE (es:Entity {id: 'es', key: '|person|c', name: 'C', normName: 'c', type: 'person'}) "
        "CREATE (:Alias {id: 'xs', norm: 'as', entityId: 'es'})-[:ALIAS_OF]->(es) "
        "CREATE (:Alias {id: 'xo', norm: 'ao', entityId: 'nowhere'})", {})
    memory = Memory(store, config=config)
    await memory.forget(Scope("u1", conversation_id="c1"))
    assert await alias_norms(store) == ["a1", "a2", "a9", "a9b", "ao", "as"]
    await memory.forget(Scope(""))
    assert await alias_norms(store) == ["a1", "a2", "a9", "a9b", "ao"]
    await memory.forget(Scope("u1"))
    assert await alias_norms(store) == ["a9", "a9b", "ao"]


# --- The step from version 1 ----------------------------------------------------------------------


async def aliases(store) -> list[tuple]:
    rows = await store.read("MATCH (a:Alias) RETURN a.norm AS norm, a.id AS id, a.userId AS userId ORDER BY norm, id", {})
    return [(row["norm"], row["id"], row["userId"]) for row in rows]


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


async def test_a_version_two_store_is_current_and_left_as_it_is(store, config):
    await setup(store, config)
    before = await schema_snapshot(store)
    status = await migrate(store, config)
    assert (status.version, status.action, status.applied) == (2, "current", ())
    assert await schema_snapshot(store) == before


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


@pytest.mark.parametrize("agents", [False, True])
async def test_fresh_entity_ids_keep_the_original_derivation(store, config, agents):
    from neo4j_agent_memory.keys import derived_id, entity_key

    memory = Memory(store, config=config.with_values({"agents.enabled": agents}))
    await memory.setup()
    scope = Scope("ann", agent_id="guide" if agents else None)
    key = entity_key(scope, "location", "Lima", level="workspace" if agents else None)
    entity = await memory.long_term.add_entity(scope, "Lima", "location")
    assert entity.id == derived_id("entity", key)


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


class _InterruptAt(_FailOnConstraint):
    """Stop after a particular write has reached the engine."""

    def __init__(self, store, fragment):
        self._inner = store
        self._fragment = fragment

    async def write(self, cypher, params):
        await self._inner.write(cypher, params)
        if self._fragment in cypher:
            raise RuntimeError("interrupted")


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


@pytest.mark.parametrize("draft, found", [
    (0, "draft 0"), (1, "draft 1"), (2, "draft 2"), (17, "draft 17"), (18, "draft 18"),
])
async def test_a_store_at_another_draft_is_refused_and_left_as_it_is(store, config, draft, found):
    """A store recorded at version 2 with any draft number is refused by
    setup() (read-only or not) and migrate(), naming a rebuild, and nothing is changed."""
    await setup(store, config)
    await write_record(store, schemaDraft=draft)
    before = await schema_snapshot(store)
    for call in (lambda: setup(store, config), lambda: setup(store, config, read_only=True),
                 lambda: migrate(store, config)):
        with pytest.raises(UpgradeRequiredError) as raised:
            await call()
        assert f"schema version 2 with {found}" in raised.value.found
        assert raised.value.required.startswith("rebuild the store")
    assert await schema_snapshot(store) == before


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


async def test_setup_counts_nodes_missing_any_part_of_a_key_without_repairing_them(store, config):
    await setup(store, config)
    await store.write("CREATE (:Message), (:Message), (:Entity {id:'e'}), (:MemoryRevision {identifier:'i'})", {})
    before = await dump(store)
    with pytest.raises(SchemaError) as error:
        await setup(store, config)
    for count in ("Message: 2", "Entity: 1", "MemoryRevision: 1"):
        assert count in str(error.value)
    assert await dump(store) == before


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


async def _reopened(store, *, read_only: bool = False):
    """A new store object over the same data: a second connection to Neo4j's database; Relate's
    file reopened after its writer is closed (relate-db refuses the two side by side)."""
    if isinstance(store, Neo4jStore):
        return Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE, read_only=read_only)
    await store.close()
    return await RelateStore.open(store.path, read_only=read_only)


async def test_a_read_only_store_at_version_1_is_refused_before_anything_is_written(store, config):
    await make_version_1_store(store)
    before = await schema_snapshot(store)
    reader = await _reopened(store, read_only=True)
    try:
        with pytest.raises(UpgradeRequiredError, match="schema version 1"):
            await setup(reader, config)
        with pytest.raises(ReadOnlyError, match="stays at schema version 1"):
            await migrate(reader, config)
        assert await schema_snapshot(reader) == before
        assert await aliases(reader) == [("acme corp", None, None), ("bob", None, None), ("ghost", None, None),
                                         ("robbie", None, None)]
    finally:
        await reader.close()


# --- Writes into a store at another version or draft ---------------------------------------------


async def test_a_write_into_a_version_1_store_is_refused_and_reads_still_work(store, config):
    """A Memory that never called setup() writes nothing into a store at version 1: the write raises
    the UpgradeRequiredError naming migrate(); a read goes through; after migrate() writes do."""
    await make_version_1_store(store)
    memory = Memory(store, config=config)
    before = await contents(store)
    with pytest.raises(UpgradeRequiredError) as raised:
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "hello"}])
    assert str(raised.value) == ("The store is at schema version 1; nothing was written. "
                                 "Needed: migrate() to bring it to schema version 2")
    assert await contents(store) == before
    assert [m.id for m in (await memory.short_term.get_conversation(Scope("u1", conversation_id="c1"))).messages] == [
        "m1", "m2"]
    await migrate(store, config)
    assert len(await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "hello"}])) == 1


@pytest.mark.parametrize("record, found, needed", [
    ({"schemaDraft": 3}, "The store is at schema version 2 with draft 3; nothing was written",
     "rebuild the store"),
    ({"schemaVersion": 3, "schemaDraft": None}, "The store is at schema version 3, newer than this library's 2; "
     "nothing was written", "a release of neo4j-agent-memory that supports schema version 3"),
])
async def test_a_write_into_a_store_at_another_draft_or_a_newer_version_is_refused(store, config, record, found, needed):
    await setup(store, config)
    await write_record(store, **record)
    reopened = await _reopened(store)  # a new store object, whose record the first write reads
    try:
        memory = Memory(reopened, config=config)
        with pytest.raises(UpgradeRequiredError) as raised:
            await memory.long_term.add_entity(Scope("u1"), "Ada", "person")
        assert (raised.value.found, raised.value.required.split(":")[0]) == (found, needed)
        assert await reopened.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]
        assert (await memory.search("Ada", Scope("u1"))).hits == ()
    finally:
        await reopened.close()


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


async def test_fresh_skill_vector_index_has_no_namespace_filter(store, config):
    await setup(store, config)
    assert dict((await schema_snapshot(store))["vector_properties"])["idx_skill_embedding"] == ("embedding", "space")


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
