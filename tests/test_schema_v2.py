"""Schema version 2: its objects, the constraints and indexes it adds to version 1, the
step that migrates a version 1 store, and the draft rule, on both backends."""

from __future__ import annotations

import asyncio

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import Memory, ReadOnlyError, SchemaError, Scope, UpgradeRequiredError, migrate, setup
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema import MIGRATIONS, v1, v2
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from support.recording import dump
from support.schema_stores import (
    ADDED,
    KEY_CONSTRAINTS,
    REPEATING,
    REPLACED,
    aliases,
    contents,
    make_version_1_store,
    record,
    schema_snapshot,
    write_record,
)

CURRENT_RECORD = {"schemaVersion": 2, "schemaDraft": None, "embeddingModel": "test-embedder", "embeddingDimensions": DIM}
# --- The declarations -------------------------------------------------------------------------


def test_version_2_keys_every_label_the_core_writes_and_the_tools_name():
    keys = {(key.label, key.properties) for key in v2.KEY_CONSTRAINT_OBJECTS}
    assert keys == {*((label, ("id",)) for label in (
        "Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall", "Observation", "Reflection", "Skill",
        "SkillVersion", "SkillStep", "SkillComponent", "DistillationRun", "Community", "EntityPath", "Alias",
        "Agent", "CriteriaRevision", "Marker", "EntityContribution", "Tombstone", "Withdrawal",
        "Verdict", "RunSet", "JournalEntry", "Proposal", "INCLUDES", "Ontology", "OntologyRevision", "WriteGuardAbort", *REPEATING)),
        ("Tool", ("toolName",)), ("MemoryRevision", ("identifier", "rev")),
        *(("WriteGuardAbort", (field,)) for field in ("second", "third", "invalid")),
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


async def test_a_version_two_store_is_current_and_left_as_it_is(store, config):
    await setup(store, config)
    before = await schema_snapshot(store)
    status = await migrate(store, config)
    assert (status.version, status.action, status.applied) == (2, "current", ())
    assert await schema_snapshot(store) == before


@pytest.mark.parametrize("agents", [False, True])
async def test_fresh_entity_ids_keep_the_original_derivation(store, config, agents):
    from neo4j_agent_memory.keys import derived_id, entity_key

    memory = Memory(store, config=config.with_values({"agents.enabled": agents}))
    await memory.setup()
    scope = Scope("ann", agent_id="guide" if agents else None)
    key = entity_key(scope, "location", "Lima", level="workspace" if agents else None)
    entity = await memory.long_term.add_entity(scope, "Lima", "location")
    assert entity.id == derived_id("entity", key)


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


async def test_setup_counts_nodes_missing_any_part_of_a_key_without_repairing_them(store, config):
    await setup(store, config)
    await store.write("CREATE (:Message), (:Message), (:Entity {id:'e'}), (:MemoryRevision {identifier:'i'})", {})
    before = await dump(store)
    with pytest.raises(SchemaError) as error:
        await setup(store, config)
    for count in ("Message: 2", "Entity: 1", "MemoryRevision: 1"):
        assert count in str(error.value)
    assert await dump(store) == before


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


async def test_fresh_skill_vector_index_has_no_namespace_filter(store, config):
    await setup(store, config)
    assert dict((await schema_snapshot(store))["vector_properties"])["idx_skill_embedding"] == ("embedding", "space")
