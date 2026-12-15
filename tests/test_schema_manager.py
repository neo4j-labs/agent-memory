"""The schema manager: setup, verification, migration from NAMS-provisioned and version 1 stores,
and the refusals that change nothing, on both backends."""

from __future__ import annotations

import re

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import (
    EmbeddingConfig,
    EmbeddingMismatchError,
    Memory,
    MemoryConfig,
    SchemaError,
    Scope,
    UpgradeRequiredError,
    migrate,
    setup,
)
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema import CURRENT_VERSION, MIGRATIONS, Migration, v1, v2
from neo4j_agent_memory.schema.manager import _await_indexes
from support.schema_stores import provision_like_nams, record, schema_snapshot


def statement_name(statement: str) -> str:
    return re.search(r"(?:INDEX|CONSTRAINT) (\w+)", statement).group(1)


# --- setup() -------------------------------------------------------------------


CURRENT_RECORD = {"schemaVersion": 2, "schemaDraft": None, "embeddingModel": "test-embedder", "embeddingDimensions": DIM}


async def test_setup_on_an_empty_store_creates_schema_version_2(store, config):
    """An empty store gets version 2 without a development draft, with every
    key's constraint in place of NAMS's range index on the same property (ADR 0242)."""
    status = await setup(store, config)

    assert (status.version, status.action, status.applied) == (2, "created", ())
    assert await record(store) == CURRENT_RECORD
    [schema] = await store.read("MATCH (m:PipelineMeta {id:'schema'}) RETURN properties(m) AS props", {})
    assert "schemaDraft" not in schema["props"]
    snapshot = await schema_snapshot(store)
    present = {name for name, _ in snapshot["indexes"]} | set(snapshot["constraints"])
    expected = {statement_name(s) for s in v2.fresh_store_statements(DIM)}
    assert expected <= present, sorted(expected - present)
    assert {"message_id", "conversation_id", "tool_toolname", "alias_id", "community_id"} <= set(snapshot["constraints"])
    # A constraint's own index has the constraint's name; NAMS's range index on the key is gone.
    assert not {"idx_message_id", "idx_conversation_id", "idx_tool_toolname"} & present
    filters = {name: properties[1:] for name, properties in snapshot["vector_properties"]}
    for name, wanted in v1.SCOPE_FILTERS.items():
        assert set(filters[name]) == {"space", *wanted}, name
    online = await store.read(Q.SHOW_INDEXES, {})
    assert all(row["state"] == "ONLINE" for row in online)


async def test_setup_twice_verifies_and_changes_nothing(store, config):
    await setup(store, config)
    before = await schema_snapshot(store)

    status = await setup(store, config)

    assert (status.version, status.action) == (2, "verified")
    assert (status.embedding_model, status.embedding_dimensions) == ("test-embedder", DIM)
    assert await schema_snapshot(store) == before


@pytest.mark.parametrize("read_only", [False, True])
async def test_setup_on_a_current_store_reports_missing_indexes_and_constraints(store, config, read_only):
    """A store at the current version whose indexes or constraints were dropped is not
    reported as verified: setup() raises SchemaError naming each one, and changes nothing."""
    await setup(store, config)
    await store.write("DROP INDEX idx_entity_fulltext", {})
    await store.write("DROP CONSTRAINT entity_key", {})
    before = await schema_snapshot(store)

    with pytest.raises(SchemaError) as raised:
        await setup(store, config, read_only=read_only)
    message = str(raised.value)
    assert "idx_entity_fulltext" in message and "entity_key" in message, message
    assert "schema version 2" in message
    assert await schema_snapshot(store) == before

    # Re-created as the reference lists them, the store verifies again.
    await store.write("CREATE FULLTEXT INDEX idx_entity_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.description]", {})
    await store.write("CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE", {})
    await _await_indexes(store, 60)
    assert (await setup(store, config, read_only=read_only)).action == "verified"


async def test_setup_refuses_a_different_embedding_dimension(store, config):
    await setup(store, config)
    before = await schema_snapshot(store)

    with pytest.raises(EmbeddingMismatchError, match=rf"{DIM * 2}.*{DIM}"):
        await setup(store, config.with_values({"embedding.dimensions": DIM * 2}))

    assert await schema_snapshot(store) == before


async def test_setup_refuses_a_different_embedding_model(store, config):
    await setup(store, config)
    with pytest.raises(EmbeddingMismatchError, match="other-embedder"):
        await setup(store, config.with_values({"embedding.model": "other-embedder"}))


async def test_setup_pins_the_model_on_a_store_recorded_without_one(store, config):
    await setup(store, config.with_values({"embedding.model": None}))
    assert (await record(store))["embeddingModel"] is None

    status = await setup(store, config)

    assert (status.action, status.embedding_model) == ("verified", "test-embedder")
    assert await record(store) == CURRENT_RECORD
    with pytest.raises(EmbeddingMismatchError, match="other-embedder"):
        await setup(store, config.with_values({"embedding.model": "other-embedder"}))


async def test_migrate_pins_the_model_on_a_store_recorded_without_one(store, config):
    await setup(store, config.with_values({"embedding.model": None}))

    status = await migrate(store, config)

    assert (status.action, status.embedding_model) == ("current", "test-embedder")
    assert (await record(store))["embeddingModel"] == "test-embedder"
    with pytest.raises(EmbeddingMismatchError, match="other-embedder"):
        await migrate(store, config.with_values({"embedding.model": "other-embedder"}))


async def test_the_status_reports_the_recorded_model_when_none_is_configured(store, config):
    await setup(store, config)
    unconfigured = config.with_values({"embedding.model": None})
    assert (await setup(store, unconfigured)).embedding_model == "test-embedder"
    assert (await migrate(store, unconfigured)).embedding_model == "test-embedder"
    assert (await record(store))["embeddingModel"] == "test-embedder"


async def test_setup_refuses_leftover_vector_indexes_of_another_size(store, config):
    await store.write(v2.SKILL_VECTOR.statement(DIM * 2), {})  # idx_skill_embedding, wrong size
    with pytest.raises(EmbeddingMismatchError, match="idx_skill_embedding"):
        await setup(store, config)
    assert await record(store) is None


async def test_setup_refuses_a_store_with_data_and_no_schema(store, config):
    await store.write("CREATE (:Note {id: 'n1', text: 'from some other application'})", {})
    with pytest.raises(SchemaError, match="no schema record"):
        await setup(store, config)
    with pytest.raises(SchemaError, match="no schema record"):
        await migrate(store, config)
    assert await record(store) is None
    assert [r for r in (await schema_snapshot(store))["indexes"]] == []


@pytest.mark.parametrize("version", [0, -1, "1"])
async def test_setup_refuses_an_invalid_version_record(store, config, version):
    await setup(store, config)
    await store.write(Q.META_WRITE, {"id": v1.META_ID, "workspaceId": "", "meta": {"schemaVersion": version}})
    with pytest.raises(SchemaError, match="invalid version"):
        await setup(store, config)
    with pytest.raises(SchemaError, match="invalid version"):
        await migrate(store, config)


# A store at an older version is covered by the trial migration below: with the
# trial step registered, version 1 is the older one.


async def test_setup_refuses_a_store_at_a_newer_version(store, config):
    await setup(store, config)
    await store.write(Q.META_WRITE, {"id": v1.META_ID, "workspaceId": "", "meta": {"schemaVersion": 9}})
    with pytest.raises(UpgradeRequiredError, match="version 9.*newer") as raised:
        await setup(store, config)
    assert "supports schema version 9" in raised.value.required
    with pytest.raises(UpgradeRequiredError, match="newer"):
        await migrate(store, config)


# --- A store NAMS provisioned ----------------------------------------------------


async def search(store, scope: Scope, vector: list[float], k: int) -> list[dict]:
    query = Q.for_scope(
        scope,
        user=Q.MESSAGE_VECTOR_SEARCH_USER,
        shared=Q.MESSAGE_VECTOR_SEARCH_SHARED,
        user_conversation=Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION,
        shared_conversation=Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION,
    )
    return await store.read(query, {**scope.params(), "embedding": vector, "k": k, "fetch": k * 10})


async def test_setup_refuses_a_nams_store_and_migrate_upgrades_it(store, config):
    await provision_like_nams(store)
    with pytest.raises(Exception, match="(?i)filter"):
        await search(store, Scope("bob"), axis(0), 3)  # NAMS's indexes cannot filter
    before = await schema_snapshot(store)

    with pytest.raises(UpgradeRequiredError) as raised:
        await setup(store, config)
    assert "provisioned by NAMS" in raised.value.found and "idx_message_embedding" in raised.value.found
    assert "migrate()" in raised.value.required
    assert await schema_snapshot(store) == before  # setup() changed nothing

    status = await migrate(store, config)

    assert (status.version, status.action, len(status.applied)) == (2, "migrated", 2)
    assert await record(store) == CURRENT_RECORD
    [entity] = await store.read("MATCH (e:Entity {id:'e-shared'}) RETURN properties(e) AS item", {})
    assert entity["item"]["key"] == "w:|organization|acme"
    assert entity["item"]["space"] == "org:" and entity["item"]["identifier"] and entity["item"]["rev"]
    assert (await setup(store, config)).action == "verified"

    bob = await search(store, Scope("bob"), axis(0), 3)
    assert sorted(r["id"] for r in bob) == ["m-bob-0", "m-bob-1", "m-bob-2"]  # all tie on score
    alice = await search(store, Scope("alice", conversation_id="conv-alice"), axis(0), 5)
    assert len(alice) == 5 and {r["userId"] for r in alice} == {"alice"}
    shared = await search(store, Scope(""), axis(0), 5)
    assert sorted(r["id"] for r in shared) == ["m-shared-0", "m-shared-1"]
    # NAMS's userId '' is now the core's shared (no userId), so the shared scope reads it.
    assert await store.read("MATCH (n) WHERE n.userId = '' RETURN n.id AS id", {}) == []
    shared_memory = Memory(store, config=config)
    conversation = await shared_memory.short_term.get_conversation(Scope("", conversation_id="conv-shared"))
    assert sorted(m.id for m in conversation.messages) == ["m-shared-0", "m-shared-1"]
    assert (await shared_memory.long_term.get_entity(Scope(""), "e-shared")).name == "Acme"
    assert [t.id for t in await shared_memory.reasoning.list_traces(Scope(""))] == ["rt-shared"]
    # NAMS's own bookkeeping is untouched.
    flags = await store.read("MATCH (m:PipelineMeta {id: 'resolution'}) RETURN m.normNameReady AS ready", {})
    assert flags == [{"ready": True}]

    again = await migrate(store, config)
    assert (again.action, again.applied) == ("current", ())


async def test_a_nams_store_refuses_writes_until_migrate(store, config):
    """A store NAMS provisioned: before migrate() it has no schema record, so a
    write raises SchemaError naming migrate() and writes nothing; after migrate() writes go through."""
    await provision_like_nams(store)
    memory = Memory(store, config=config)
    with pytest.raises(SchemaError, match=r"migrate\(\) first"):
        await memory.remember(Scope("alice", conversation_id="conv-new"), [{"role": "user", "content": "hello"}])
    with pytest.raises(SchemaError, match=r"migrate\(\) first"):
        await memory.forget(Scope("bob", conversation_id="conv-bob"))
    assert (await store.read("MATCH (m:Message) RETURN count(m) AS n", {}))[0]["n"] == 17
    await migrate(store, config)
    assert len(await memory.remember(Scope("alice", conversation_id="conv-new"), [{"role": "user", "content": "hello"}])) == 1


async def test_an_interrupted_nams_upgrade_is_finished_by_migrate(store, config):
    await provision_like_nams(store)
    upgrade = v1.upgrade_from_nams_statements(DIM)
    for statement in upgrade[:9]:  # the seven drops and two re-creates
        await store.write(statement, {})

    with pytest.raises(UpgradeRequiredError, match="not finished"):
        await setup(store, config)
    assert (await migrate(store, config)).version == 2
    assert len(await search(store, Scope("bob"), axis(1), 3)) == 3


class _FailOnFirstVectorCreate:
    """Wraps a store so the first CREATE VECTOR INDEX fails, as if the process
    died right after the upgrade dropped NAMS's vector indexes."""

    def __init__(self, inner) -> None:
        self._inner = inner

    async def read(self, cypher, params):
        return await self._inner.read(cypher, params)

    async def write(self, cypher, params):
        if cypher.startswith("CREATE VECTOR INDEX"):
            raise RuntimeError("interrupted")
        await self._inner.write(cypher, params)

    async def write_batch(self, ops):
        await self._inner.write_batch(ops)

    async def close(self):
        await self._inner.close()


async def test_an_upgrade_interrupted_after_its_drops_keeps_the_dimension(store, config):
    await provision_like_nams(store)
    with pytest.raises(RuntimeError, match="interrupted"):
        await migrate(_FailOnFirstVectorCreate(store), config)
    assert await store.read(Q.SHOW_VECTOR_INDEXES, {}) == []  # every NAMS vector index is gone

    with pytest.raises(UpgradeRequiredError, match="not finished"):
        await setup(store, config)
    # Nothing is left to compare against but what the upgrade recorded first.
    with pytest.raises(EmbeddingMismatchError, match=rf"{DIM * 2}.*{DIM}"):
        await migrate(store, config.with_values({"embedding.dimensions": DIM * 2}))
    assert await store.read(Q.SHOW_VECTOR_INDEXES, {}) == []

    status = await migrate(store, config)
    assert (status.version, status.action) == (2, "migrated")
    assert await record(store) == CURRENT_RECORD
    assert len(await search(store, Scope("bob"), axis(1), 3)) == 3


async def test_migrate_refuses_a_nams_store_of_another_dimension(store, config):
    await provision_like_nams(store)
    with pytest.raises(EmbeddingMismatchError, match="idx_message_embedding"):
        await migrate(store, config.with_values({"embedding.dimensions": DIM * 2}))
    assert await record(store) is None


# --- A trial schema change through migrate() ---------------------------------------


def trial_migration(calls: list[int]) -> Migration:
    """A stand-in next version: one new index and a data change, both idempotent."""

    async def apply(store, dimensions: int) -> None:
        calls.append(dimensions)
        await store.write("CREATE INDEX trial_v3_marker IF NOT EXISTS FOR (n:TrialMarker) ON (n.key)", {})
        await store.write("MERGE (n:TrialMarker {key: 'v3'}) SET n.dimensions = $d", {"d": dimensions})

    return Migration(CURRENT_VERSION, CURRENT_VERSION + 1, "trial: add TrialMarker", apply)


async def test_a_trial_migration_runs_through_migrate_once(store, config):
    await setup(store, config)
    calls: list[int] = []
    with_trial = (*MIGRATIONS, trial_migration(calls))

    with pytest.raises(UpgradeRequiredError, match="version 2.*version 3"):
        await setup(store, config, migrations=with_trial)
    assert calls == []

    status = await migrate(store, config, migrations=with_trial)
    assert (status.version, status.action, status.applied) == (3, "migrated", ("trial: add TrialMarker",))
    assert calls == [DIM]
    assert await record(store) == {**CURRENT_RECORD, "schemaVersion": 3, "schemaDraft": None}
    names = {row["name"] for row in await store.read(Q.SHOW_INDEXES, {})}
    assert "trial_v3_marker" in names
    assert await store.read("MATCH (n:TrialMarker) RETURN n.key AS key, n.dimensions AS d", {}) == [{"key": "v3", "d": DIM}]

    before = await schema_snapshot(store)
    again = await migrate(store, config, migrations=with_trial)
    assert (again.version, again.action, again.applied) == (3, "current", ())
    assert calls == [DIM]
    assert await schema_snapshot(store) == before

    assert (await setup(store, config, migrations=with_trial)).action == "verified"
    with pytest.raises(UpgradeRequiredError, match="newer"):
        await setup(store, config)  # this library without the trial step only knows version 2


async def test_migrate_chains_steps_from_a_nams_store(store, config):
    await provision_like_nams(store)
    calls: list[int] = []
    status = await migrate(store, config, migrations=(*MIGRATIONS, trial_migration(calls)))
    assert status.version == 3 and len(status.applied) == 3 and calls == [DIM]
    assert len(await search(store, Scope("bob"), axis(1), 3)) == 3


async def test_setup_on_an_empty_store_lands_on_the_newest_version(store, config):
    calls: list[int] = []
    status = await setup(store, config, migrations=(*MIGRATIONS, trial_migration(calls)))
    assert (status.version, status.action, len(status.applied)) == (3, "created", 1)


async def test_a_gap_in_the_migration_chain_is_an_error(store, config):
    await setup(store, config)

    async def noop(store, dimensions):
        return None

    with pytest.raises(SchemaError, match="no migration from schema version 2"):
        await migrate(store, config, migrations=(*MIGRATIONS, Migration(3, 4, "orphan", noop)))
    assert (await record(store))["schemaVersion"] == 2


def test_default_config_targets_schema_version_2():
    assert CURRENT_VERSION == v2.SCHEMA_VERSION == 2
    assert MemoryConfig().embedding == EmbeddingConfig()


async def test_setup_refuses_legacy_wildcard_identities(store, config):
    from support.recording import dump

    await setup(store, config)
    await store.write("CREATE (:Other {userId:'*'}), (:Conversation {id:'run*1', userId:'user:V'})", {})
    for record in (
        "Agent {id:'a*'}", "Conversation {id:'c', userId:'x*'}", "Conversation {id:'c', agentId:'a*b'}",
        "Statement {id:'s', identifier:'i', space:'user:*'}", "Statement {id:'s', identifier:'i', space:'agent:a*'}",
        "Statement {id:'s', identifier:'i', space:'team:*'}", "Statement {id:'s', identifier:'i', teamId:'x*'}",
        "Statement {id:'s', identifier:'i', space:'team:t', forUserId:'u*'}",
        "Statement {id:'s', identifier:'i', space:'org:', promotedFrom:'a*'}",
        "Tombstone {id:'t', space:'user:*'}", "PipelineMeta {id:'forget:bad*', workspaceId:''}",
        "PipelineMeta {id:'curation-review:2026-12-14:a*', workspaceId:''}",
        "PipelineMeta {id:'slice:desk', workspaceId:'', users:['u*']}",
        """JournalEntry {id:'j', scope:'{"team_id":"*"}'}""",
    ):
        await store.write(f"CREATE (n:{record}) SET n.legacy = true", {})
        before = await dump(store)
        for enabled in (False, True):
            memory = Memory(store, config=config.with_values({"agents.enabled": enabled}), read_only=enabled)
            with pytest.raises(SchemaError, match=r"move or erase"):
                await memory.setup()
            assert memory.origin is None
        assert await dump(store) == before
        await store.write("MATCH (n {legacy:true}) DELETE n", {})
    await store.write("""CREATE (:JournalEntry {id:'j', scope:'{"conversation_id":"*"}'})""", {})
    await store.write(
        "CREATE (:Entity {id:'a', key:'a', identifier:'a'})-[:RELATED_TO {id:'r',createdByAgent:'a*'}]->"
        "(:Entity {id:'b', key:'b', identifier:'b'})", {})
    with pytest.raises(SchemaError, match="move or erase"):
        await setup(store, config)
    await store.write("MATCH ()-[r:RELATED_TO]->() DELETE r", {})
    assert (await setup(store, config)).action == "verified"


async def test_setup_checks_typed_agent_attribution_without_an_agent_record(store, config):
    from support.recording import dump

    await setup(store, config)
    await store.write(
        "CREATE (:CriteriaRevision {id:'rev', agentId:'a', createdBy:'a*', createdByKind:'agent'})", {})
    before = await dump(store)
    with pytest.raises(SchemaError, match="move or erase"):
        await setup(store, config)
    assert await dump(store) == before

    # Human IDs and free-form program attribution are not space identifiers.
    await store.write("MATCH (r:CriteriaRevision) SET r.createdByKind = 'human'", {})
    await store.write("CREATE (:OntologyRevision {id:'schema-rev', createdBy:'*'})", {})
    assert (await setup(store, config)).action == "verified"

    await store.write(
        "CREATE (:Entity {id:'a', key:'a', identifier:'a'})-[:SAME_AS {reviewedBy:'a*', reviewedByKind:'agent'}]->"
        "(:Entity {id:'b', key:'b', identifier:'b'})", {})
    before = await dump(store)
    with pytest.raises(SchemaError, match="move or erase"):
        await setup(store, config, read_only=True)
    assert await dump(store) == before
