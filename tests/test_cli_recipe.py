"""A direct state merge, using the same shell script included in the guide."""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from support.cli_recipe import CLI, push_recipe
from support.recording import dump


# The standalone CLI is optional and separate from the embedded Python package.
# When present, the ordinary Neo4j fixture enforces NAM_TEST_REQUIRE_NEO4J.
if CLI:
    async def test_neo4j_cli_push_is_idempotent(neo4j_store, config, tmp_path):
        await Memory(neo4j_store, config=config).setup()
        memory = Memory(await RelateStore.open(tmp_path / "work.rl"), config=config)
        try:
            await memory.setup()
            user = Scope("alice")
            a = await memory.long_term.add_entity(user, "A", "city")
            b = await memory.long_term.add_entity(user, "B", "city")
            for kind in ("visits", "passes", "KNOWS"):
                await memory.long_term.add_relationship(user, a.id, b.id, kind)
            fact = await memory.long_term.add_fact(user, "A", "is", "a city")
            # Simulate the local marker, including malformed local markers on
            # control records. An unmarked endpoint must stay behind too.
            await memory.store.write(
                "CREATE (:Tombstone {id:'t'}), (:Withdrawal {id:'w'}), "
                "(:PipelineMeta {id:'erased:alice',workspaceId:''})", {})
            await memory.store.write("MATCH (n) SET n.syncState = 'local'", {})
            remote = await memory.long_term.add_entity(user, "C", "city")
            await memory.long_term.add_relationship(user, a.id, remote.id, "KNOWS")
            await memory.store.write("MATCH (e:Entity {id:$id}) REMOVE e.syncState", {"id": remote.id})
            fields = ("id", "identifier", "rev", "parentRevs", "space")
            projection = ", ".join(f"n.{key} AS {key}" for key in fields)
            items = f"MATCH (n) WHERE n:Entity OR n:Statement RETURN {projection} ORDER BY id"
            expected = [row for row in await memory.store.read(items, {}) if row["id"] != remote.id]
            assert {row["id"] for row in expected} == {a.id, b.id, fact.id}
        finally:
            await memory.close()

        # Only the internal id matches. A merge on key or identifier would
        # leave this entity behind alongside the newly pushed copy.
        await neo4j_store.write(
            "CREATE (:Entity {id:$id, key:'old-key', identifier:'old-identifier'})", {"id": a.id})
        empty = await dump(neo4j_store)
        await push_recipe(neo4j_store, tmp_path, dry_run=True)
        assert await dump(neo4j_store) == empty
        await push_recipe(neo4j_store, tmp_path)
        once = await dump(neo4j_store)
        assert await neo4j_store.read(items, {}) == expected
        assert {row["props"]["id"] for row in once["nodes"]} == {a.id, b.id, fact.id, "store", "schema"}
        assert sorted(r["type"] for r in once["relationships"]) == ["KNOWS", "RELATED_TO", "RELATED_TO"]
        assert len({r["props"]["id"] for r in once["relationships"]}) == 3
        await push_recipe(neo4j_store, tmp_path)
        assert await dump(neo4j_store) == once
