"""Deletion evidence must reach every materialized copy before snapshot import."""

import json

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, SnapshotError
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from support.entity_merges import deletion_pair, references
from support.recording import RecordingStore
from test_snapshot import recovery_store
from test_write_extract import Embedder


W = Scope.workspace()


@pytest.fixture
async def live(recovery_store, config):
    # Use the parameterized store as the restore destination on both engines.
    memory = Memory(recovery_store, Embedder(), config.with_values({
        "agents.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    return memory


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("owner", ["source", "target"])
@pytest.mark.parametrize("cut", ["user", "identifier", "revision"])
async def test_restore_merged_entity(store, live, tmp_path, method, owner, cut):
    source, target, revision, fact = await deletion_pair(live, method, owner, alternative=cut == "revision")
    private, public = (source, target) if owner == "source" else (target, source)
    before = tmp_path / "merged.jsonl"
    await snapshot_graph(live.store, before)
    # The endpoints of CONTRIBUTES_TO and ALIAS_OF need not have been seen yet.
    header, *records = before.read_text().splitlines()
    records.sort(key=lambda line: json.loads(line)["t"] != "rel")
    before.write_text("\n".join([header, *records]) + "\n")
    rev = revision if cut == "revision" else None
    if cut == "user":
        await live.forget(Scope("u"))
    else:
        await live.forget_memory(W, private.identifier, rev=rev, reason="legal")

    restored = Memory(store, config=live.config)
    await restored.setup()
    assert (await restore_graph(store, before, forgotten=live.store)).skipped > 0
    await restored.setup()
    for memory in (live, restored):
        with pytest.raises(NotFoundError):
            await memory.lookup(W, private.identifier, rev=rev)
        get = memory.long_term.get_entity_by_name
        assert (await get(W, "PUBLIC NAME")).id == (target.id if rev else public.id)
        found = await get(W, private.name)
        assert (found.id if found else None) == (target.id if rev else None)
        assert await memory.store.read(
            "MATCH (f:Fact)-[:ABOUT]->(e:Entity) RETURN f.id AS fact, e.id AS id", {}
        ) == [{"fact": fact.id, "id": private.id if rev else public.id}]
    for entity in ([public, private] if rev else [public]):
        [expected] = await live.lookup(W, entity.identifier)
        [actual] = await restored.lookup(W, entity.identifier)
        assert (actual.item.aliases, actual.item.description, actual.item.merged_into) == (
            expected.item.aliases, expected.item.description, expected.item.merged_into)
    for query in (
        "MATCH (a:Alias) OPTIONAL MATCH (a)-[:ALIAS_OF]->(e) RETURN a.norm AS norm, e.id AS id ORDER BY norm",
        "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e) RETURN c.rev AS rev, e.id AS id ORDER BY rev",
    ):
        assert await store.read(query, {}) == await live.store.read(query, {})
    assert sorted(await references(store), key=str) == sorted(await references(live.store), key=str)
    assert "PrivateBody" not in str(await store.read("MATCH (n) RETURN properties(n)", {}))
    for row in await store.read("MATCH (e:Entity) RETURN e.name AS name, e.description AS d, e.embedding AS v", {}):
        text = f"{row['name']}: {row['d']}" if row["d"] else row["name"]
        assert row["v"] is None or row["v"] == pytest.approx(Embedder().embed_query(text))


@pytest.mark.parametrize("revision_only", [False, True])
async def test_interrupted_restore_never_imports_erased_copies(store, live, tmp_path, revision_only):
    source, target, rev, _ = await deletion_pair(live, "confirm", "source", alternative=revision_only)
    before = tmp_path / "merged.jsonl"
    await snapshot_graph(live.store, before)
    await live.forget_memory(W, source.identifier, rev=rev if revision_only else None, reason="legal")
    await Memory(store, config=live.config).setup()

    class StopAtLinks(RecordingStore):
        async def write(self, cypher, params):
            if any("target" in row for row in params.get("rows", ())):
                raise RuntimeError("interrupted after node batches")
            await super().write(cypher, params)

    recording = StopAtLinks(store)
    with pytest.raises(SnapshotError, match="interrupted after node batches"):
        await restore_graph(recording, before, forgotten=live.store)
    assert "PrivateBody" not in str(recording.calls)
    if not revision_only:
        assert "private name" not in str(recording.calls).lower()
    entities = [row["props"] for op, _, params in recording.calls if op == "write"
                for row in params.get("rows", ()) if row["key"] in {source.id, target.id}]
    assert len(entities) == (2 if revision_only else 1)
    assert all("embedding" not in row for row in entities)


async def test_restore_keeps_newer_independent_description(store, live, tmp_path):
    source, target, _, _ = await deletion_pair(live, "confirm", "source")
    await live.long_term.add_entity(Scope("v"), target.name, "company", description="Independent")
    before = tmp_path / "newer.jsonl"
    await snapshot_graph(live.store, before)
    await live.forget(Scope("u"))
    await Memory(store, config=live.config).setup()
    await restore_graph(store, before, forgotten=live.store)
    [row] = await store.read("MATCH (e:Entity) RETURN e.description AS d, e.embedding AS v, e.aliases AS aliases", {})
    assert row["aliases"] == ["PUBLIC NAME"] and row["d"] == "Independent"
    assert row["v"] == pytest.approx(Embedder().embed_query("Public Name: Independent"))


async def test_restore_member_of_already_absent_target(store, live, tmp_path):
    source, target, _, _ = await deletion_pair(live, "confirm", "target")
    await live.forget(Scope("u"))
    # A prior recovery kept a reference to the removed target.
    await live.store.write("MATCH (e:Entity {id:$id}) SET e.mergedInto=$gone, e.mergedAt=$at",
                           {"id": source.id, "gone": target.id, "at": live._now()})
    path = tmp_path / "dangling.jsonl"
    await snapshot_graph(live.store, path)
    restored = Memory(store, config=live.config)
    await restored.setup()
    await restore_graph(store, path)
    await restored.setup()
    assert (await restored.long_term.get_entity_by_name(W, source.name)).id == source.id
    assert await store.read("MATCH (e:Entity) RETURN e.mergedInto AS owner, e.mergedAt AS at", {}) == [
        {"owner": None, "at": None}]
