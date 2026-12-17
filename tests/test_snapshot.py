"""Graph snapshots: what `snapshot_graph` writes, what `restore_graph` accepts, and the schema version
it records, on both backends."""

from __future__ import annotations

import json
import os
import stat

import pytest

from conftest import DIM, open_neo4j, wipe_neo4j
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope, keys
from neo4j_agent_memory.errors import SnapshotError
from neo4j_agent_memory.snapshot import restore_graph, restore_relate, snapshot_graph, snapshot_relate
from neo4j_agent_memory.stores import RelateStore

WORDS = ["budget", "travel", "python", "weather", "pizza", "alice", "acme"]
ALICE = Scope("alice", conversation_id="c-alice")
BOB = Scope("bob", conversation_id="c-bob")
QUERIES = ["budget", "travel plans", "acme", "pizza python", "nothing matches xyzzy"]


class VocabEmbedder:
    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for word in text.lower().split():
            if word in WORDS:
                vector[WORDS.index(word)] += 1.0
        if not any(vector):
            vector[-1] = 1.0
        return vector


async def populate(memory: Memory) -> None:
    await memory.setup()
    for scope, texts in ((ALICE, ["my budget is 6200", "travel to Rome in May", "I like pizza"]), (BOB, ["bob budget note"])):
        await memory.remember(scope, [{"role": "user", "content": text} for text in texts])
    acme = await memory.long_term.add_entity(ALICE, "Acme", "ORGANIZATION", description="alice acme employer")
    rome = await memory.long_term.add_entity(ALICE, "Rome", "LOCATION")
    await memory.long_term.add_relationship(ALICE, acme.id, rome.id, "LOCATED_IN")
    await memory.long_term.add_relationship(ALICE, acme.id, rome.id, "SPONSORS")  # falls back to RELATED_TO with a predicate
    await memory.long_term.add_fact(ALICE, "Acme", "LOCATED_IN", "Rome")
    await memory.long_term.add_preference(ALICE, "food", "likes pizza")
    trace = await memory.reasoning.start_trace(ALICE, "plan the budget for travel")
    step = await memory.reasoning.add_step(ALICE, trace.id, thought="add it up", action="sum")
    await memory.reasoning.record_tool_call(ALICE, step.id, "calculator", {"a": 1})
    await memory.reasoning.record_tool_call(ALICE, step.id, "search", {"q": "x"})


async def shape(store) -> dict:
    return {
        "nodes": (await store.read("MATCH (n) RETURN count(n) AS n", {}))[0]["n"],
        "relationships": (await store.read("MATCH ()-[r]->() RETURN count(r) AS n", {}))[0]["n"],
        "by_labels": sorted((tuple(sorted(r["l"])), r["n"]) for r in await store.read("MATCH (n) WITH labels(n) AS l RETURN [x IN l | x] AS l, count(*) AS n", {})),
        "by_type": sorted((r["t"], r["n"]) for r in await store.read("MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n", {})),
    }


async def dump(store) -> dict:
    """Every node (labels and every property, embeddings and datetimes included)
    and every relationship (type, ends and every property), in a stable order."""
    nodes = await store.read("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props", {})
    rels = await store.read(
        "MATCH (a)-[r]->(b) RETURN coalesce(a.id, a.toolName) AS source, type(r) AS type, "
        "coalesce(b.id, b.toolName) AS target, properties(r) AS props",
        {},
    )
    return {
        "nodes": sorted(((sorted(n["labels"]), n["props"]) for n in nodes), key=lambda n: (n[0], str(n[1].get("id") or n[1].get("toolName")))),
        "relationships": sorted(((r["source"], r["type"], r["target"], r["props"]) for r in rels), key=lambda r: (r[:3], str(r[3].get("id")), repr(sorted(r[3].items())))),
    }


async def searches(memory: Memory) -> tuple[list, list]:
    """The hits of every query, and separately the leg reports."""
    hits_out, legs_out = [], []
    for scope in (ALICE, BOB):
        for query in QUERIES:
            result = await memory.search(query, scope, kinds=["message", "fact", "entity", "trace", "preference"], k=20)
            # k is above the number of items, so nothing is cut off; equal scores come back in either order.
            hits = [(h.kind, h.id, {leg: round(score, 5) for leg, score in h.scores.items()}) for h in result.hits]
            hits_out.append(sorted(hits, key=lambda hit: (hit[0], -max(hit[2].values()), hit[1])))
            legs_out.append([(leg.kind, leg.leg, leg.status) for leg in result.legs])
    return hits_out, legs_out


@pytest.fixture
def config() -> MemoryConfig:
    return MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


async def fresh(kind: str, tmp_path, name: str):
    if kind == "neo4j":
        return await open_neo4j()
    return await RelateStore.open(tmp_path / f"{name}.rl")


@pytest.mark.parametrize("backend", ["neo4j", "relate"])
async def test_a_round_trip_keeps_counts_and_search_results(backend, tmp_path, config):
    source = await fresh(backend, tmp_path, "source")
    memory = Memory(source, embedder=VocabEmbedder(), config=config)
    try:
        await populate(memory)
        before_shape, before_search, before_dump = await shape(source), await searches(memory), await dump(source)
        info = await snapshot_graph(source, tmp_path / "snap.jsonl")
    finally:
        if backend == "relate":
            await memory.close()
    assert info.nodes + 2 == before_shape["nodes"]  # schema and origin live in the header
    assert before_shape["relationships"] == info.relationships > 0
    assert any(t == "RELATED_TO" for t, _ in before_shape["by_type"]) and any(l == ("Fact", "Statement") for l, _ in before_shape["by_labels"])
    before_hits, _ = before_search
    assert sum(1 for hits in before_hits if hits) >= 5  # most queries found something to compare
    assert {kind for hits in before_hits for kind, _, _ in hits} == {"message", "fact", "entity", "trace", "preference"}
    assert len(before_dump["nodes"]) == before_shape["nodes"] and any("embedding" in props for _, props in before_dump["nodes"])

    if backend == "neo4j":
        await wipe_neo4j(source)
        target = source
    else:
        target = await fresh(backend, tmp_path, "target")
    restored = Memory(target, embedder=VocabEmbedder(), config=config)
    try:
        await restored.setup()
        assert (await shape(target))["nodes"] == 2  # only the schema and origin records
        again = await restore_graph(target, tmp_path / "snap.jsonl")
        assert again == info
        await restored.setup()
        assert restored.origin == memory.origin == json.loads((tmp_path / "snap.jsonl").read_text().splitlines()[0])["origin"]
        assert await shape(target) == before_shape
        assert await dump(target) == before_dump  # every label, property and relationship, unchanged
        assert await searches(restored) == before_search
    finally:
        await restored.close()


async def test_learned_rule_round_trip_preserves_properties_and_links(store, tmp_path):
    from test_recall_procedures import learned

    await learned(store)
    before = await dump(store)
    [rule] = [props for labels, props in before["nodes"] if labels == ["Rule", "Statement"]]
    path = tmp_path / "rules.jsonl"
    info = await snapshot_graph(store, path)
    header, *rows = map(json.loads, path.read_text().splitlines())
    assert header["nodes"] == info.nodes == sum(row.get("t") == "node" for row in rows)
    assert header["relationships"] == info.relationships == len(before["relationships"])
    assert [row["sourceLabel"] for row in rows
            if row.get("source") == rule["id"] and row["type"] == "GROUNDED_IN"] == ["Statement", "Statement"]
    assert [row["targetLabel"] for row in rows
            if row.get("target") == rule["id"] and row["type"] == "GOVERNED_BY"] == ["Statement"]

    await store.write("MATCH (n) WHERE NOT n:PipelineMeta DETACH DELETE n", {})
    assert await restore_graph(store, path) == info
    assert await dump(store) == before


@pytest.mark.parametrize("erase", ["user", "rule"])
async def test_recovery_skips_a_forgotten_learned_rule(store, tmp_path, recovery_store, erase):
    from test_recall_procedures import learned

    memory = await learned(store)
    [rule] = await store.read("MATCH (s:Statement) WHERE s:Rule RETURN s.id AS id, s.identifier AS identifier", {})
    path = tmp_path / "rules.jsonl"
    await snapshot_graph(store, path)
    if erase == "user":
        await memory.forget(Scope("u1"))
    else:
        await memory.forget_memory(Scope("u1"), rule["identifier"], reason="user_request")

    restored = await restore_graph(recovery_store, path, forgotten=store)
    assert restored.skipped > 0
    assert not await recovery_store.read("MATCH (s:Statement {id: $id}) RETURN s.id", {"id": rule["id"]})
    assert not await recovery_store.read("MATCH (s:Rule) RETURN s.id", {})


async def test_restoring_twice_is_refused_not_duplicated(store, config, tmp_path):
    memory = Memory(store, embedder=VocabEmbedder(), config=config)
    await populate(memory)
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    with pytest.raises(SnapshotError, match="already holds data"):
        await restore_graph(store, tmp_path / "snap.jsonl")


async def test_restore_checks_the_target_schema(store, config, tmp_path):
    memory = Memory(store, embedder=VocabEmbedder(), config=config)
    await populate(memory)
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    other = await RelateStore.open(tmp_path / "other.rl")
    try:
        with pytest.raises(SnapshotError, match="no schema record"):
            await restore_graph(other, tmp_path / "snap.jsonl")
        await Memory(other, config=MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM + 1))).setup()
        with pytest.raises(SnapshotError, match="differ"):
            await restore_graph(other, tmp_path / "snap.jsonl")
    finally:
        await other.close()


@pytest.mark.parametrize("draft", [1, None, 17])
async def test_a_snapshot_has_no_draft_and_a_header_naming_one_is_refused(store, config, tmp_path, draft):
    memory = Memory(store, embedder=VocabEmbedder(), config=config)
    await populate(memory)
    path = tmp_path / "snap.jsonl"
    await snapshot_graph(store, path)
    header, *rest = path.read_text().splitlines()
    meta = json.loads(header)["meta"]
    assert meta == {"schemaVersion": 2, "embeddingModel": "test-embedder", "embeddingDimensions": DIM}
    meta["schemaDraft"] = draft
    path.write_text("\n".join([json.dumps({**json.loads(header), "meta": meta}), *rest]) + "\n")
    target = await RelateStore.open(tmp_path / "target.rl")
    try:
        await Memory(target, config=config).setup()
        with pytest.raises(SnapshotError, match="rebuild"):
            await restore_graph(target, path)
    finally:
        await target.close()


async def test_a_file_that_is_not_a_snapshot_is_refused(store, config, tmp_path):
    await Memory(store, config=config).setup()
    (tmp_path / "bad.jsonl").write_text(json.dumps({"hello": 1}) + "\n")
    with pytest.raises(SnapshotError, match="not a version 1 snapshot"):
        await restore_graph(store, tmp_path / "bad.jsonl")


async def test_a_store_without_a_schema_cannot_be_snapshotted(store, tmp_path):
    with pytest.raises(SnapshotError, match="setup"):
        await snapshot_graph(store, tmp_path / "snap.jsonl")


async def test_a_node_the_snapshot_cannot_hold_is_reported_not_dropped(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write("CREATE (:Mystery {id: 'x'})", {})
    with pytest.raises(SnapshotError, match="Mystery"):
        await snapshot_graph(store, tmp_path / "snap.jsonl")
    assert not (tmp_path / "snap.jsonl").exists()


async def test_a_known_node_with_an_extra_unknown_label_is_refused_at_snapshot(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write("CREATE (:Entity:Person {id: 'x', key: 'k'})", {})
    with pytest.raises(SnapshotError, match="Person"):
        await snapshot_graph(store, tmp_path / "snap.jsonl")
    assert not (tmp_path / "snap.jsonl").exists()


async def test_a_snapshot_file_with_an_unknown_label_is_refused_before_anything_is_written(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write("CREATE (:Entity {id: 'a', key: 'k'})", {})
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    lines = (tmp_path / "snap.jsonl").read_text().splitlines()
    header = json.loads(lines[0])
    header["nodes"] += 1
    bad = {"t": "node", "labels": ["Entity", "Person"], "key": "b", "props": {"id": "b"}}
    (tmp_path / "bad.jsonl").write_text("\n".join([json.dumps(header), *lines[1:], json.dumps(bad)]) + "\n")
    await store.write("MATCH (n) WHERE NOT n:PipelineMeta DETACH DELETE n", {})
    with pytest.raises(SnapshotError, match="Person.*nothing was restored"):
        await restore_graph(store, tmp_path / "bad.jsonl")
    assert (await shape(store))["nodes"] == 2  # only the schema and origin records


async def test_parallel_relationships_without_an_id_survive_a_round_trip(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write(
        "CREATE (c:Conversation {id: 'c'}), (m:Message {id: 'm'}), (c)-[:HAS_MESSAGE {n: 1}]->(m), (c)-[:HAS_MESSAGE {n: 2}]->(m)", {}
    )
    before = await dump(store)
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    await store.write("MATCH (n) WHERE NOT n:PipelineMeta DETACH DELETE n", {})
    info = await restore_graph(store, tmp_path / "snap.jsonl")
    assert info.relationships == 2 and await dump(store) == before


async def test_a_restore_that_fails_part_way_says_the_target_must_be_wiped(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write("CREATE (:Conversation {id: 'c'})-[:HAS_MESSAGE]->(:Message {id: 'm'})", {})
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    lines = (tmp_path / "snap.jsonl").read_text().splitlines()
    # A relationship whose end is not in the file: its batch writes nothing, so the counts differ.
    rel = json.loads(next(line for line in lines if '"t":"rel"' in line))
    rel["target"] = "missing"
    (tmp_path / "bad.jsonl").write_text("\n".join([*(l for l in lines if '"t":"rel"' not in l), json.dumps(rel)]) + "\n")
    await store.write("MATCH (n) WHERE NOT n:PipelineMeta DETACH DELETE n", {})
    with pytest.raises(SnapshotError, match="partial restore, so wipe it"):
        await restore_graph(store, tmp_path / "bad.jsonl")


async def test_a_node_with_no_id_is_reported_not_dropped(store, config, tmp_path):
    await Memory(store, config=config).setup()
    await store.write("CREATE (:Message {content: 'no id'})", {})
    with pytest.raises(SnapshotError, match="lacks its id"):
        await snapshot_graph(store, tmp_path / "snap.jsonl")
    assert not (tmp_path / "snap.jsonl").exists()


# --- Embedded Relate: the file copy ---------------------------------------------------


async def test_a_relate_store_file_copies_when_closed_and_the_copy_searches_the_same(tmp_path, config):
    path = tmp_path / "live.rl"
    store = await RelateStore.open(path)
    memory = Memory(store, embedder=VocabEmbedder(), config=config)
    await populate(memory)
    before_shape, before_search, before_dump = await shape(store), await searches(memory), await dump(store)

    with pytest.raises(SnapshotError, match="Close the store first"):
        await snapshot_relate(path, tmp_path / "snap.rl")
    await memory.close()

    await snapshot_relate(path, tmp_path / "snap.rl")
    with pytest.raises(SnapshotError, match="already exists"):
        await snapshot_relate(path, tmp_path / "snap.rl")
    await restore_relate(tmp_path / "snap.rl", tmp_path / "restored.rl")

    restored_store = await RelateStore.open(tmp_path / "restored.rl")
    restored = Memory(restored_store, embedder=VocabEmbedder(), config=config)
    try:
        assert await shape(restored_store) == before_shape
        assert await dump(restored_store) == before_dump
        assert await searches(restored) == before_search
        # Changing the restored store leaves the snapshot as it was.
        await restored.remember(ALICE, [{"role": "user", "content": "one more budget note"}])
    finally:
        await restored.close()
    again = await RelateStore.open(tmp_path / "snap.rl")
    try:
        assert await shape(again) == before_shape
    finally:
        await again.close()


async def test_restore_relate_refuses_a_held_target_and_a_missing_snapshot(tmp_path):
    held = await RelateStore.open(tmp_path / "held.rl")
    try:
        (tmp_path / "snap.rl").write_bytes(b"")
        with pytest.raises(SnapshotError):
            await restore_relate(tmp_path / "snap.rl", tmp_path / "held.rl", overwrite=True)
        with pytest.raises(SnapshotError, match="does not exist"):
            await restore_relate(tmp_path / "nope.rl", tmp_path / "target.rl")
    finally:
        await held.close()


# --- File modes ---------------------------------------------------------------------

posix_only = pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")


@pytest.fixture
def umask_022():
    old = os.umask(0o022)  # the usual default, which would leave a plain copy readable by every user
    try:
        yield
    finally:
        os.umask(old)


def mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@posix_only
async def test_relate_snapshots_and_restored_files_are_readable_by_their_owner_only(tmp_path, config, umask_022):
    memory = Memory(await RelateStore.open(tmp_path / "live.rl"), embedder=VocabEmbedder(), config=config)
    await populate(memory)
    await memory.close()
    assert mode(tmp_path / "live.rl") == 0o600  # relate-db's own choice
    await snapshot_relate(tmp_path / "live.rl", tmp_path / "snap.rl")
    assert mode(tmp_path / "snap.rl") == 0o600
    await restore_relate(tmp_path / "snap.rl", tmp_path / "restored.rl")
    assert mode(tmp_path / "restored.rl") == 0o600
    # A file replaced with overwrite=True, and a partial copy left by an interrupted run, get the mode too.
    (tmp_path / "old.rl").write_bytes(b"")
    (tmp_path / "old.rl.partial").write_bytes(b"left over")
    os.chmod(tmp_path / "old.rl.partial", 0o644)
    old = await RelateStore.open(tmp_path / "old.rl")  # a store file, so the overwrite check accepts it
    await old.close()
    os.chmod(tmp_path / "old.rl", 0o644)
    await restore_relate(tmp_path / "snap.rl", tmp_path / "old.rl", overwrite=True)
    assert mode(tmp_path / "old.rl") == 0o600


@posix_only
async def test_a_graph_snapshot_is_readable_by_its_owner_only(store, config, tmp_path, umask_022):
    await populate(Memory(store, embedder=VocabEmbedder(), config=config))
    await snapshot_graph(store, tmp_path / "snap.jsonl")
    assert mode(tmp_path / "snap.jsonl") == 0o600


async def test_a_failed_relate_copy_leaves_no_partial_file(tmp_path, config, monkeypatch):
    """Like snapshot_graph, a file copy that fails part way removes its partial file: it holds a
    user's whole store."""
    import neo4j_agent_memory.snapshot as snapshot_module

    memory = Memory(await RelateStore.open(tmp_path / "live.rl"), embedder=VocabEmbedder(), config=config)
    await populate(memory)
    await memory.close()

    def failing(reader, writer, *args):
        writer.write(reader.read(100))
        raise OSError("disk full")

    monkeypatch.setattr(snapshot_module.shutil, "copyfileobj", failing)
    with pytest.raises(OSError, match="disk full"):
        await snapshot_relate(tmp_path / "live.rl", tmp_path / "snap.rl")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["live.rl"]


async def test_restore_of_a_header_without_origin_keeps_the_target_origin(store, config, tmp_path):
    memory = Memory(store, config=config)
    await memory.setup()
    original = memory.origin
    path = tmp_path / "empty.jsonl"
    await snapshot_graph(store, path)
    header = json.loads(path.read_text())
    assert header.pop("origin") == original
    path.write_text(json.dumps(header) + "\n")
    await restore_graph(store, path)
    await memory.setup()
    assert memory.origin == original


@pytest.fixture
async def recovery_store(tmp_path, config):
    # Restore without enabling curation. Deletion evidence still applies.
    store = await RelateStore.open(tmp_path / "recovery.rl")
    try:
        await Memory(store, config=config).setup()
        yield store
    finally:
        await store.close()


async def test_recovery_adds_membership_to_an_older_version_two_snapshot(store, config, tmp_path, recovery_store):
    from test_curation_proposals import pair

    _, proposal = await pair(store, config)
    await store.write("MATCH (:Proposal)-[r:SUPPORTED_BY]->() DELETE r", {})
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await restore_graph(recovery_store, before)
    assert await recovery_store.read(
        "MATCH (p:Proposal)-[:SUPPORTED_BY]->(s:Statement) RETURN s.id AS id ORDER BY id", {}
    ) == [{"id": i} for i in sorted(row["id"] for row in proposal.support)]


async def test_recovery_adds_review_ids_to_an_older_version_two_snapshot(store, config, tmp_path, recovery_store):
    await Memory(store, config=config).setup()
    pairs = [
        dict(source="b", target="c", status="pending"),
        dict(source="d", target="e", status="rejected"),
        dict(source="g", target="h", status="rejected"),
        dict(source="z", target="a", status="rejected"),
    ]
    await store.write(
        "UNWIND $pairs AS pair "
        "CREATE (:Entity {id:pair.source})-[:SAME_AS {status:pair.status}]->(:Entity {id:pair.target})",
        {"pairs": pairs})
    before = tmp_path / "pairs.jsonl"
    await snapshot_graph(store, before)
    await restore_graph(recovery_store, before)
    assert await recovery_store.read(
        "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) RETURN a.id AS source, b.id AS target, "
        "r.status AS status, r.itemId AS id ORDER BY source", {}
    ) == [{**pair, "id": keys.derived_id("same_as", pair["source"], pair["target"])} for pair in pairs]


@pytest.mark.parametrize("lost", ["candidate", "supporter"])
async def test_recovery_cannot_restore_stale_review_evidence(store, config, tmp_path, recovery_store, lost):
    from test_curation_proposals import W, pair

    memory, proposal = await pair(store, config)
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    if lost == "candidate":
        await memory.forget(Scope("sam"))
        survivor = proposal.support[1]["id"]
    else:
        # An unmerged supporter has no PROPOSES edge.
        [item] = await store.read(
            "MATCH (s:Statement {id:$id}) RETURN s.identifier AS identifier, s.rev AS rev",
            {"id": proposal.support[1]["id"]})
        await memory.forget_memory(W, item["identifier"], rev=item["rev"], reason="user_request")
        survivor = proposal.item_id
    await restore_graph(recovery_store, before, forgotten=store)
    assert not await recovery_store.read("MATCH (p:Proposal) RETURN p.id", {})
    assert await recovery_store.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": survivor}]


@pytest.mark.parametrize("denial", [False, True])
async def test_recovery_invalidates_a_proposal_after_its_comparison_is_removed(
        store, config, tmp_path, recovery_store, denial):
    from test_curation_agent_erasure import W, _compared

    memory, proposal = await _compared(store, config, denial)
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.curation.remove(W, [proposal.target_id])
    await restore_graph(recovery_store, before, forgotten=store)
    assert not await recovery_store.read("MATCH (p:Proposal) RETURN p.id", {})
    assert {r["id"] for r in await recovery_store.read("MATCH (s:Statement) RETURN s.id AS id", {})} == {
        row["id"] for row in proposal.support
    }


async def test_recovery_drops_erased_summary_copies_and_keeps_other_reviews(store, config, tmp_path, recovery_store):
    from test_curation_proposals import W, evidence
    from write_fakes import ScriptedLLM

    settings = {"agents.enabled": True, "curation.enabled": True, "summarize.enabled": True,
                "summarize.reflect_min_observations": 1, "curation.redact": lambda text: text}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"review copy"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert len(rows) == 4
    private = next(row for row in rows if row.support[0]["agent_id"] == "a")
    await memory.review.decide(W, private.id, "reject", reason="private review note")
    before, after = tmp_path / "before.jsonl", tmp_path / "after.jsonl"
    await snapshot_graph(store, before)
    await memory.forget(Scope("sam"))
    await snapshot_graph(store, after)
    await restore_graph(recovery_store, before, forgotten=after)
    query = "MATCH (p:Proposal) RETURN properties(p) AS props ORDER BY p.id"
    survivors = await store.read(query, {})
    assert len(survivors) == 2 and all(r["props"]["agentId"] == "b" for r in survivors)
    assert await recovery_store.read(query, {}) == survivors


@pytest.mark.parametrize("remove_group", [False, True])
async def test_recovery_accounts_for_merged_support(store, config, tmp_path, recovery_store, remove_group):
    from neo4j_agent_memory import queries as Q

    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    for user in ("u", "v"):
        await memory.remember(Scope(user, "run-" + user, agent_id="a"),
                              [{"id": "m-" + user, "role": "user", "content": "source " + user}])
    owner = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    member = await memory.long_term.add_fact(Scope("v", agent_id="a"), "Museum", "opens", "daily", level="agent")
    await store.write_batch([
        (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]}),
        ("MATCH (s:Statement {id:$id}), (m:Statement {id:$member}), (u:Message {id:'m-u'}), (v:Message {id:'m-v'}) "
         "SET s.conversationId='run-u' CREATE (s)-[:EXTRACTED_FROM]->(u), (m)-[:EXTRACTED_FROM]->(v) "
         "CREATE (:Proposal {id:'p',status:'promoted',itemId:$id,kind:'fact',supportIds:$ids,"
         "inputs:'private inputs',reviewText:'private text',previousBinding:'u'})-[:PROPOSES]->(s)",
         {"id": owner.id, "member": member.id, "ids": [owner.id, member.id]}),
    ])
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    if remove_group:
        await memory.curation.remove(Scope.workspace(), [owner.id])
    else:
        await memory.forget(Scope("u"))
    await restore_graph(recovery_store, before, forgotten=store)
    assert not await recovery_store.read("MATCH (p:Proposal) RETURN p.id", {})
    query = "MATCH (s:Statement) RETURN s.id AS id, s.mergedInto AS owner, s.boundUserId AS user"
    expected = [] if remove_group else [{"id": member.id, "owner": None, "user": "v"}]
    assert await store.read(query, {}) == expected
    assert await recovery_store.read(query, {}) == expected


async def test_recovery_does_not_restore_an_erased_private_conversation(store, config, tmp_path, recovery_store):
    from test_curation_proposals import W, evidence

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    fact = await memory.long_term.add_fact(Scope("u", "private-run", agent_id="a"), "Pier", "opens", "Monday",
                                           level="agent")
    await memory.review.release(W, [fact.id])
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    await memory.review.decide(W, proposal.id, "promote")
    await evidence(memory, "v", "a", run="remaining")
    await store.write("MATCH (s:Statement {id:$id}), (m:Message {id:'m-remaining'}) "
                      "CREATE (s)-[:EXTRACTED_FROM]->(m)", {"id": fact.id})
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.forget(Scope("u"))
    await restore_graph(recovery_store, before, forgotten=store)
    for database in (store, recovery_store):
        assert await database.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": fact.id}]
        assert not await database.read("MATCH (p:Proposal) WHERE p.previousConversation IS NOT NULL RETURN p", {})


@pytest.mark.parametrize("erased", [False, True])
async def test_team_history_restores_with_private_erasure_route(store, config, tmp_path, recovery_store, erased):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner = Scope("alice", team_id="t")
    other = Scope("bob", team_id="t")
    fact = await memory.long_term.add_fact(owner, "Desk", "uses", "rail", level="team")
    decision = await memory.reasoning.record_decision(owner, chosen="bus", level="team")
    edited = await memory.reasoning.set_decision_outcome(other, decision.id, "late")
    await memory.forget_memory(owner, decision.identifier, rev=edited.rev, reason="error")
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    if erased:
        await memory.forget(Scope("alice"))
    await restore_graph(recovery_store, before, forgotten=store)
    if not erased:
        recovered = Memory(recovery_store, config=memory.config)
        await recovered.setup()
        [live] = await recovered.lookup(other, fact.identifier)
        [earlier] = await recovered.lookup(other, decision.identifier, rev=decision.rev)
        assert live.item.id == fact.id and earlier.item.chosen == "bus"
        assert "alice" not in repr((live, earlier))
        await recovered.forget(Scope("alice"))
    assert not await recovery_store.read("MATCH (s:Statement) RETURN s.id", {})
    assert not await recovery_store.read("MATCH (r:MemoryRevision) RETURN r.rev", {})


async def test_restore_rechecks_entity_and_relationship_support(store, config, tmp_path, recovery_store):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    alice, bob = Scope("alice", agent_id="a"), Scope("bob", agent_id="a")
    first = await memory.long_term.add_entity(bob, "First", "person", description="Shared")
    second = await memory.long_term.add_entity(bob, "Second", "person")
    await memory.long_term.add_entity(alice, "First", "person", description="Private")
    link = memory.long_term.add_relationship
    await link(bob, first.id, second.id, "KNOWS", properties={"note": "Retain"})
    await link(alice, first.id, second.id, "KNOWS", properties={"note": "Private"})
    await link(alice, first.id, second.id, "met", properties={"extra": "Private"})
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.forget(Scope("alice"))
    await restore_graph(recovery_store, before, forgotten=store)
    assert "Private" not in str(await dump(recovery_store))
    assert await recovery_store.read(
        "MATCH (:Entity)-[r]->(:Entity) RETURN type(r) AS kind, r.note AS note", {}) == [
            {"kind": "KNOWS", "note": "Retain"}]
    assert await recovery_store.read("MATCH (e:Entity {id:$id}) RETURN e.description AS d",
                                     {"id": first.id}) == [{"d": "Shared"}]
