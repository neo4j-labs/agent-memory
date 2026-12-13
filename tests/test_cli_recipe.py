"""A direct state merge, using the same shell script included in the guide."""

import shlex

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from support.cli_recipe import CLI, EXAMPLES, push_recipe
from support.recording import dump


async def test_cli_query_selects_only_local_current_content(tmp_path, config):
    """Execute the guide's selector even when the standalone CLI is absent."""
    memory = Memory(await RelateStore.open(tmp_path / "work.rl"), config=config)
    try:
        await memory.setup()
        user = Scope("alice", "chat")
        first = await memory.reasoning.record_decision(user, chosen="bus")
        current = await memory.reasoning.record_decision(user, chosen="train", decision_id=first.id)
        assert first.rev != current.rev
        await memory.store.write(
            "CREATE (:Tombstone {id:'t'}), (:Withdrawal {id:'w'}), "
            "(:PipelineMeta {id:'erased:alice', workspaceId:''}), "
            "(:Entity {id:'q', key:'q', space:'quarantine:'})", {})
        await memory.store.write("MATCH (n) SET n.syncState = 'local'", {})
        assert await memory.store.read("MATCH (r:MemoryRevision) RETURN r.chosen AS prior", {}) == [{"prior": "bus"}]
        args = shlex.split((EXAMPLES / "push.sh").read_text())
        query = args[args.index("--query") + 1]
        rows = await memory.store.read(query.replace("RETURN n, r, m", "RETURN n.chosen AS chosen, n.rev AS rev"), {})
        assert rows == [{"chosen": "train", "rev": current.rev}]
    finally:
        await memory.close()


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
            old = await memory.reasoning.record_decision(Scope("alice", "chat"), chosen="bus")
            current = await memory.reasoning.record_decision(Scope("alice", "chat"), chosen="train", decision_id=old.id)
            assert old.rev != current.rev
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
            assert {row["id"] for row in expected} == {a.id, b.id, fact.id, current.id}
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
        assert {row["props"]["id"] for row in once["nodes"]} == {a.id, b.id, fact.id, current.id, "store", "schema"}
        assert not await neo4j_store.read("MATCH (r:MemoryRevision) RETURN r.rev", {})
        assert await neo4j_store.read("MATCH (d:Decision) RETURN d.chosen AS chosen", {}) == [{"chosen": "train"}]
        assert sorted(r["type"] for r in once["relationships"]) == ["KNOWS", "RELATED_TO", "RELATED_TO"]
        assert len({r["props"]["id"] for r in once["relationships"]}) == 3
        await push_recipe(neo4j_store, tmp_path)
        assert await dump(neo4j_store) == once
