"""Server-side selection uses the session's actual grants."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from neo4j_agent_memory import ConflictError, Grant, Memory, Principal, ReadOnlyError, Scope, SessionContext, StoreError, VisibilityError
from neo4j_agent_memory import _slice_export, _slice_format, _slice_queries as S, queries as Q
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.slices import SliceBudget, read_info
from neo4j_agent_memory.spaces import grants_user_agent
from support.sync_cases import A, NOW, seed, server, session

async def test_export_selects_only_readable_spaces(store, config, tmp_path):
    memory = await server(store, config)
    await seed(memory)
    path = tmp_path / "pull"
    info = await session(memory).slices.export(path=path, users=["sam"])
    assert read_info(path) == info
    assert info.spaces == ("org:", "agent:desk", "team:red", "user:sam")
    assert info.agent_id == "desk" and info.origin == memory.origin
    assert path.stat().st_mode & 0o777 == 0o600
    header, records = read(path)
    nodes = [r for r in records if r["t"] == "node"]
    assert len(nodes) == info.nodes == header["nodes"]
    assert [r["key"] for r in nodes if "Message" in r["labels"]] == ["m-run-a"]
    assert {r["props"]["text"] for r in nodes if "Fact" in r["labels"]} == {"team name red", "fact for run-a"}
    for node in nodes:
        if set(node["labels"]) & {"Statement", "Entity"}:
            assert all(node["props"][k] for k in ("identifier", "rev", "space"))
    assert not any(word in path.read_text() for word in ("grants", "team:blue", "agent:other", "user:lee"))


async def test_budget_and_pin(store, config, tmp_path):
    memory = await server(store, config)
    entity = await seed(memory)
    path = tmp_path / "pull"
    for budget in (SliceBudget(0, 10000), SliceBudget(10, 1)):
        await session(memory).slices.export(path=path, budget=budget)
        header, records = read(path)
        assert not header["budgetedNodes"] and not header["budgetedBytes"]
        assert entity.id not in repr(records) and "team name red" in repr(records)
        info = await session(memory).slices.export(path=path, budget=budget, pinned=[entity.id, "missing", "m-run-b"])
        assert info.withdrawn == ("missing", "m-run-b")
        assert entity.id in path.read_text()


def test_remote_budget_uses_the_smaller_limit_independently(config):
    from neo4j_agent_memory._slice_export import remote_budget

    limits = config.with_values({"slices.max_items": 5, "slices.max_bytes": 100}).slices
    assert remote_budget(limits, None) == SliceBudget(5, 100)
    assert remote_budget(limits, SliceBudget(8, 50)) == SliceBudget(5, 50)
    assert remote_budget(limits, SliceBudget(3, 200)) == SliceBudget(3, 100)
    assert remote_budget(limits, SliceBudget(0, 0)) == SliceBudget(0, 0)


async def test_direct_export_keeps_explicit_budget(store, config, tmp_path):
    memory = await server(store, config.with_values({"slices.max_items": 1, "slices.max_bytes": 1}))
    for name in ("Acme", "Delta"):
        await memory.long_term.add_entity(A, name, "organization")
    path = tmp_path / "slice"
    await memory.slices.export("desk", principal=Principal("desk", "agent"),
                               grants=grants_user_agent("sam", "desk"), path=path, budget=SliceBudget(2, 10_000))
    header, _ = read(path)
    assert header["budget"] == {"max_items": 2, "max_bytes": 10_000}
    assert header["budgetedNodes"] == 2


async def test_program_export_requires_bound_agent_and_current_grants(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import ScopeError

    memory = await server(store, config)
    await seed(memory)
    path = tmp_path / "slice"
    agent = Principal("desk", "agent")
    grants = grants_user_agent("sam", "desk", "red")
    export = memory.slices.export
    result = await export("desk", principal=agent, grants=grants, users=["sam"], path=path)
    assert result.spaces == ("org:", "agent:desk", "team:red", "user:sam")
    assert "grants" not in path.read_text()
    original = path.read_bytes()

    async def forbidden(*args, **kwargs):
        pytest.fail("the key must be authorized before reading the store")

    monkeypatch.setattr(memory.store, "read", forbidden)
    with pytest.raises(TypeError):
        await export("desk", users=["sam"], path=path)
    for principal in (Principal("desk", "human"), Principal("other", "agent")):
        with pytest.raises(ScopeError):
            await export("desk", principal=principal, grants=grants, path=path)
    with pytest.raises(ScopeError):
        await export("desk", principal=agent, grants=grants, users=["lee"], path=path)
    with pytest.raises(VisibilityError):
        await export("desk", principal=agent, grants=[Grant("user:sam", "write")], users=["sam"], path=path)
    assert path.read_bytes() == original


async def test_grant_failures_precede_store_reads(store, config, tmp_path, monkeypatch):
    memory = await server(store, config)
    def forbidden(*args, **kwargs):
        pytest.fail("grant checks must run before reading")
    monkeypatch.setattr(memory, "_read", forbidden)
    grants = (Grant("org:", "read"), Grant("agent:desk", "read"), Grant("user:sam", "write"))
    for i in range(len(grants)):
        with pytest.raises(VisibilityError):
            await session(memory, grants[:i] + grants[i+1:]).slices.export(users=["sam"], path=tmp_path / "out")
    with pytest.raises(VisibilityError):
        await session(memory).slices.export(users=["lee"], path=tmp_path / "out")
    assert not (tmp_path / "out").exists()


async def test_ledger_window_scope_and_actor_fields(store, config, tmp_path):
    from datetime import timedelta
    from neo4j_agent_memory import forgetting, keys
    memory = await server(store, config)
    spaces = ("org:", "agent:desk", "team:red", "user:sam", "agent:other", "team:blue", "user:lee")
    ids = [keys.new_id() for _ in spaces]
    for identifier, space in zip(ids, spaces):
        await memory._write_metadata([forgetting.record_op(
            [dict(identifier=identifier, space=space)], origin=memory.origin, at=NOW, reason="legal",
            by="private-actor", by_kind="human")])
        await forgetting.write_withdrawal(memory, identifier=identifier, rev=keys.new_rev(), space=space,
                                          by="private-actor")
    await memory._write_metadata([forgetting.record_op(
        [dict(identifier=keys.new_id(), space="org:")], origin=memory.origin, at=NOW - timedelta(days=9),
        reason="error", by="private-actor", by_kind="human")])
    for user in ("sam", "lee"):
        await store.write("CREATE (:PipelineMeta {id:$id, workspaceId:'', erasedAt:$at, erasureReason:'legal', "
                          "erasedBy:'private-actor'})", {"id": "forget:" + user, "at": NOW - timedelta(days=90)})
    path = tmp_path / "export"
    info = await session(memory).slices.export(path=path, users=["sam"])
    assert (info.tombstones, info.withdrawals, info.erasures) == (4, 2, 1)
    _, rows = read(path)
    assert {r["identifier"] for r in rows if r["t"] == "tombstone"} == set(ids[:4])
    assert {r["space"] for r in rows if r["t"] == "withdrawal"} == {"org:", "team:red"}
    assert all("space" not in r for r in rows if r["t"] == "tombstone")
    assert [r["user"] for r in rows if r["t"] == "erasure"] == ["sam"]
    assert "private-actor" not in path.read_text()


async def test_vectors_and_workspace_budget_order(store, config, tmp_path):
    memory = await server(store, config)
    first = await seed(memory)
    high = await memory.long_term.add_entity(A, "Delta", "organization")
    await store.write("MATCH (n:Entity {id:$id}) SET n.salience=50.0", {"id": high.id})
    # A mention by the same agent for a different user, or by another
    # agent for the same user, must not influence the caller's ranking.
    await store.write("MATCH (m:Message), (n:Entity {id:$id}) WHERE m.id IN ['m-run-b','m-run-c'] "
                      "MERGE (m)-[:MENTIONS]->(n)", {"id": first.id})
    path = tmp_path / "export"
    await session(memory).slices.export(path=path, users=["sam"], budget=SliceBudget(1, 100000))
    _, rows = read(path)
    assert [r["key"] for r in rows if "Entity" in r.get("labels", [])] == [high.id]
    await store.write("MATCH (m:Message {id:'m-run-a'}), (n:Entity {id:$id}) "
                      "SET m.embedding=$vector, n.embedding=$vector MERGE (m)-[:MENTIONS]->(n)",
                      {"id": first.id, "vector": [1.0] * config.embedding.dimensions})
    for personal in (False, True):
        await session(memory).slices.export(path=path, users=["sam"], personal_vectors=personal,
                                            budget=SliceBudget(1, 100000))
        _, rows = read(path)
        nodes = {r["key"]:r["props"] for r in rows if r["t"] == "node"}
        assert high.id not in nodes and nodes[first.id]["embedding"]
        assert ("embedding" in nodes["m-run-a"]) is personal


def test_slice_vocabulary_tracks_schema():
    import json
    from pathlib import Path
    from neo4j_agent_memory.schema.slices import LABELS, RELATIONSHIPS

    graph = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/graph-schema.json"
    data = json.loads(graph.read_text())
    from neo4j_agent_memory._slice_format import RESERVED

    excluded = RESERVED
    for group, allowed in (("labels", LABELS), ("relationshipTypes", RELATIONSHIPS)):
        for item in data[group]:
            if item["name"] in allowed:
                declared = {p["name"] for p in item["properties"]} - excluded
                assert declared <= set(allowed[item["name"]]), item["name"]


async def test_workspace_budget_ranks_unmarked_and_curated_statements_together(store, config, tmp_path):
    writer = Memory(store, config=config, clock=lambda: NOW)
    await writer.setup()
    for key in ("a", "c"):
        await writer.long_term.add_fact(Scope(""), "Shop", "stocks", key, statement_id=key)
    source = await server(store, config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await source.long_term.add_fact(Scope(""), "Shop", "stocks", "b", statement_id="b")
    # Equal timestamps leave the statement id to break ties across both kinds.
    path = tmp_path / "slice"
    await session(source).slices.export(path=path, budget=SliceBudget(2, 10000))
    header, records = read(path)
    assert header["budgetedNodes"] == 2
    assert {r["key"]: r["props"].get("curated") for r in records} == {"a": None, "b": True}


async def test_entity_budget_never_separates_curated_claim(store, config, tmp_path):
    memory = await server(store, config)
    entity = await memory.long_term.add_entity(A, "Acme", "organization")
    fact = await memory.long_term.add_fact(A, "Acme", "owns", "the desk", level="agent")
    # A promotion normally creates this state. Keep this selection test independent of scoring.
    await store.write("MATCH (e:Entity {id:$entity}), (f:Statement {id:$fact}) SET f.space='org:', f.curated=true "
                      "REMOVE f.agentId, f.boundUserId MERGE (f)-[:ABOUT]->(e)", {"entity": entity.id, "fact": fact.id})
    path = tmp_path / "slice"
    export = session(memory).slices.export
    await export(path=path, budget=SliceBudget(1, 100000))
    header, rows = read(path)
    assert header["nodes"] == 0 and not rows
    await export(path=path, budget=SliceBudget(2, 100000))
    header, rows = read(path)
    assert header["nodes"] == 2 and header["relationships"] == 1
    assert {r["key"] for r in rows if r["t"] == "node"} == {fact.id, entity.id}
    size = header["budgetedBytes"]
    await export(path=path, budget=SliceBudget(2, size - 1))
    assert read(path)[1] == []
    await export(path=path, budget=SliceBudget(2, size))
    assert read(path)[1] == rows


async def test_workbench_metadata_and_no_agent_run_disclosure(store, config, tmp_path):
    from neo4j_agent_memory.spaces import grants_agent_wide
    from neo4j_agent_memory.write.graphrag_extract import schema_text

    memory = await server(store, config)
    workspace = Scope.workspace()
    await memory.agents.create(workspace, "desk", name="Desk", criteria=["old"])
    await memory.agents.update(workspace, "desk", criteria=["new"])
    await memory.agents.create(workspace, "other", name="Hidden agent", criteria=["never"])
    for key in ("assigned", "default", "hidden"):
        ontology = await memory.ontologies.create(workspace, key, name=key, schema=schema_text("general"), source="test")
        if key == "default":
            await memory.ontologies.set_default(workspace, key)
        else:
            await memory.ontologies.assign(workspace, "desk" if key == "assigned" else "other",
                                           ontology.latest_revision.id)
    await seed(memory)
    path = tmp_path / "slice"
    await session(memory, grants_agent_wide("desk")).slices.export(path=path)
    _, rows = read(path)
    assert not any("Message" in r.get("labels", ()) or "Conversation" in r.get("labels", ()) for r in rows)
    assert [r["props"]["criteria"] for r in rows if "CriteriaRevision" in r.get("labels", ())] == [["new"]]
    assert [r["key"] for r in rows if "Agent" in r.get("labels", ())] == ["desk"]
    assert {r["key"] for r in rows if "Ontology" in r.get("labels", ())} == {"assigned", "default"}
    assert {r["props"]["ontologyId"] for r in rows if "OntologyRevision" in r.get("labels", ())} == {
        "assigned", "default"}
    assert "Hidden agent" not in path.read_text()
    restricted = {"Agent", "CriteriaRevision", "Ontology", "OntologyRevision"}
    pins = [r["key"] for r in rows if restricted.intersection(r.get("labels", ()))]
    for users in (["sam"], ["sam", "lee"]):
        grants = grants_user_agent("sam", "desk") + tuple(Grant("user:" + u, "write") for u in users[1:])
        info = await session(memory, grants).slices.export(path=path, users=users, pinned=pins)
        assert set(info.withdrawn) == set(pins)
        _, rows = read(path)
        assert not any(restricted.intersection(r.get("labels", ())) for r in rows)
        assert {r["props"]["userId"] for r in rows if "Message" in r.get("labels", ())} == set(users)


async def test_interrupted_upgrade_cannot_export(store, config, tmp_path):
    from neo4j_agent_memory import UpgradeRequiredError
    from neo4j_agent_memory.slices import SessionSlices
    from support.schema_stores import make_version_1_store

    await make_version_1_store(store)
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    with pytest.raises(UpgradeRequiredError):
        await memory.setup()
    context = SessionContext("pull", "", "desk", "old-store", Principal("desk", "agent"),
                             grants_user_agent("sam", "desk"))
    path = tmp_path / "unmigrated.jsonl"
    with pytest.raises(UpgradeRequiredError):
        await SessionSlices(memory, context).export(path=path)
    with pytest.raises(UpgradeRequiredError):
        await memory.slices.export("desk", principal=context.principal, grants=context.grants, path=path)
    with pytest.raises(VisibilityError):
        await memory.slices.export("desk", principal=context.principal, grants=(), path=path)
    assert not path.exists()


async def test_user_erasure_during_selection_never_publishes_stale_bytes(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory._slice_export import _Selection

    memory = await server(store, config.with_values({"forget.batch_nodes": 10}))
    await memory.remember(A, [{"role": "user", "content": "private text"}])
    select = _Selection.select

    async def erase_before_publish(selection, **kwargs):
        await select(selection, **kwargs)
        assert any(label == "Message" for label, _ in selection.nodes)
        # A batched job can finish between two reads of the same export.
        await memory.forget(Scope("sam"))

    monkeypatch.setattr(_Selection, "select", erase_before_publish)
    path = tmp_path / "interrupted"
    with pytest.raises(VisibilityError, match="erasure"):
        await session(memory).slices.export(path=path, users=["sam"])
    assert not path.exists()


async def _sam_job(store):
    rows = await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:sam"})
    return rows[0] if rows else None


@pytest.mark.parametrize("when", ["encoding", "selection", "pending"])
async def test_peer_erasure_prevents_publication(store, config, tmp_path, monkeypatch, when):
    from neo4j_agent_memory._slice_export import _Selection
    from support.sync_cases import local_cache

    source = await server(store, config)
    peer = await server(store, config.with_values({"forget.batch_nodes": 2}))
    path = tmp_path / "out" / "slice"
    if when == "selection":
        await peer.forget(Scope("sam"))
        assert await _sam_job(store) == dict(erasedAt=NOW, generation=1, nextStatement=None)
    else:
        assert await _sam_job(store) is None
        path.parent.mkdir()
        path.write_bytes(b"previous\x00file")
    await source.remember(A, [{"role": "user", "content": "synthetic secret"}])
    loop = asyncio.get_running_loop()
    encode = _slice_format.encoded
    select = _Selection.select
    entered = False

    async def intervene():
        nonlocal entered
        assert not entered and source._flush_lock().locked() and source._forget._flushes
        entered = True
        if when == "pending":
            await peer._forget.start_erasure("sam", dict(at=NOW, reason="user_request", by=None, by_kind=None))
            assert await _sam_job(store) == dict(erasedAt=None, generation=1, nextStatement=0)
        else:
            await peer.forget(Scope("sam"))
            generation = 2 if when == "selection" else 1
            assert await _sam_job(store) == dict(erasedAt=NOW, generation=generation, nextStatement=None)

    def pause_header(row):
        if not entered and row.get("format") == _slice_format.FORMAT:
            asyncio.run_coroutine_threadsafe(intervene(), loop).result(timeout=90)
        return encode(row)

    async def pause_selection(selection, **kwargs):
        records = await select(selection, **kwargs)
        assert "synthetic secret" in repr(records)
        await intervene()
        return records

    export = session(source).slices.export
    with monkeypatch.context() as patch:
        if when == "selection":
            patch.setattr(_Selection, "select", pause_selection)
        else:
            patch.setattr(_slice_format, "encoded", pause_header)
        with pytest.raises(VisibilityError, match="erasure"):
            await export(users=["sam"], path=path)
    assert entered
    if when == "selection":
        assert not path.exists()
    else:
        assert path.read_bytes() == b"previous\x00file"
    assert not path.parent.exists() or set(path.parent.iterdir()) <= {path}
    if when == "pending":
        with pytest.raises(VisibilityError, match="pending"):
            await export(users=["sam"], path=path)
        await peer.forget(Scope("sam"))
    await source.remember(A, [{"role": "user", "content": "fresh text"}])
    info = await export(users=["sam"], path=path)
    assert read_info(path) == info and info.erasures == 1
    assert read(path)[0]["version"] == 1
    text = path.read_text()
    assert "fresh text" in text and "synthetic secret" not in text
    assert "generation" not in text.lower() and "publishers" not in text
    cache = await local_cache(config, tmp_path / "retry.rl")
    try:
        assert await cache.slices.apply(path) == info
    finally:
        await cache.close()


async def _publishers(store, user="sam"):
    rows = await store.read("MATCH (p:PipelineMeta {id:$id, workspaceId:''}) RETURN p.publishers AS tokens",
                            {"id": "publishing:forget:" + user})
    return rows[0]["tokens"] if rows else []


async def test_publication_precedes_peer_admission(store, config, tmp_path, monkeypatch):
    from support.recording import RecordingStore
    from support.scale_metrics import MeteredStore

    source = await server(MeteredStore(store), config)
    ordinary = await server(store, config)
    wrapped = await server(RecordingStore(store), config.with_values({"forget.batch_nodes": None}))
    await source.remember(A, [{"role": "user", "content": "published first"}])
    loop = asyncio.get_running_loop()
    path = tmp_path / "out" / "slice"
    calls = []

    async def attempt(token):
        assert source._flush_lock().locked() and source._forget._flushes
        for peer, user in ((ordinary, "lee"), (wrapped, "sam")):
            assert await _publishers(store, user) == [token]
            with pytest.raises(ConflictError, match="Retry erasure"):
                await peer.forget(Scope(user))
            assert not await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:" + user})
        await wrapped.forget(Scope("unrelated"))
        assert await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:unrelated"})
        # A second publisher can register and release without clearing ours.
        await session(ordinary).slices.export(users=["sam"], path=tmp_path / "second")
        assert await _publishers(store) == [token]

    def replace(temp, target):
        if target == path:
            assert temp.stat().st_mode & 0o777 == 0o600 and not path.exists()
            assert "published first" in temp.read_text()
            calls.append(read_info(temp).slice_id)
            asyncio.run_coroutine_threadsafe(attempt(calls[-1]), loop).result(timeout=90)
        return os.replace(temp, target)

    monkeypatch.setattr(_slice_export, "os", SimpleNamespace(replace=replace))
    grants = grants_user_agent("sam", "desk") + (Grant("user:lee", "write"),)
    info = await source.slices.export("desk", principal=Principal("desk", "agent"), grants=grants,
                                      users=["lee", "sam", "sam"], path=path)
    assert calls == [info.slice_id] and read_info(path) == info and info.users == ("lee", "sam")
    assert list(path.parent.iterdir()) == [path]
    assert not await _publishers(store) and not await _publishers(store, "lee")
    await ordinary.forget(Scope("sam"))
    assert await _sam_job(store) == dict(erasedAt=NOW, generation=1, nextStatement=None)


@pytest.mark.parametrize("when", ["encode", "register", "replace", "release", "write_error", "replace_error"])
async def test_publication_joins_workers(store, config, tmp_path, monkeypatch, when):
    source = await server(store, config)
    peer = await server(store, config)
    path = tmp_path / "out" / "slice"
    path.parent.mkdir()
    path.write_bytes(b"previous")
    loop = asyncio.get_running_loop()
    entered, resume = asyncio.Event(), asyncio.Event()
    calls = []
    encode = _slice_format.encoded
    guarded, batch = store.write_guarded, store.write_batch

    async def pause():
        entered.set()
        await resume.wait()

    def encode_header(row):
        if row.get("format") == _slice_format.FORMAT:
            if when == "write_error":
                raise OSError("encode failed")
            if when == "encode":
                asyncio.run_coroutine_threadsafe(pause(), loop).result(timeout=90)
        return encode(row)

    def replace(temp, target):
        calls.append(target)
        if when == "replace_error":
            raise OSError("replace failed")
        if when == "replace":
            asyncio.run_coroutine_threadsafe(pause(), loop).result(timeout=90)
        os.replace(temp, target)

    async def register(guards, ops):
        await guarded(guards, ops)
        if when == "register" and ops[0][0] == S.MARK:
            await pause()

    async def release(ops):
        if when == "release" and ops[0][0] == S.RELEASE:
            await pause()
        await batch(ops)

    with monkeypatch.context() as patch:
        patch.setattr(_slice_format, "encoded", encode_header)
        patch.setattr(_slice_export, "os", SimpleNamespace(replace=replace))
        patch.setattr(store, "write_guarded", register)
        patch.setattr(store, "write_batch", release)
        task = asyncio.create_task(session(source).slices.export(users=["sam"], path=path))
        if when.endswith("_error"):
            with pytest.raises(OSError, match="failed"):
                await task
        else:
            try:
                await asyncio.wait_for(entered.wait(), timeout=30)
                for _ in range(2):
                    task.cancel()
                    # A loop barrier lets the task receive each cancellation separately.
                    tick = loop.create_future()
                    loop.call_soon(tick.set_result, None)
                    await tick
                    assert not task.done() and source._flush_lock().locked() and source._forget._flushes
                if when != "encode":
                    assert await _publishers(store)
                    with pytest.raises(ConflictError):
                        await peer.forget(Scope("sam"))
            finally:
                resume.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
    assert not source._flush_lock().locked() and not source._forget._flushes
    assert not await _publishers(store) and list(path.parent.iterdir()) == [path]
    assert calls == ([path] if when in ("replace", "replace_error", "release") else [])
    if when in ("replace", "release"):
        assert read_info(path).complete
    else:
        assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("when", ["lost_ack", "release"])
async def test_stranded_marker_needs_explicit_recovery(store, config, tmp_path, monkeypatch, when):
    from neo4j_agent_memory import engine
    from neo4j_agent_memory.snapshot import snapshot_graph

    memory = await server(store, config)
    guarded, batch = store.write_guarded, store.write_batch
    path = tmp_path / "out" / "slice"

    async def register(guards, ops):
        await guarded(guards, ops)
        if when == "lost_ack":
            raise StoreError("commit acknowledgement lost", committed=True)

    async def release(ops):
        if ops[0][0] == S.RELEASE:
            raise StoreError("failed to release marker")
        await batch(ops)

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_guarded", register)
        patch.setattr(store, "write_batch", release)
        with pytest.raises(StoreError) as exc:
            await session(memory).slices.export(path=path, users=["sam"])
    [token] = await _publishers(store)
    assert token in exc.value.__notes__[0]
    if when == "lost_ack":
        assert exc.value.committed and not list(path.parent.iterdir())
    else:
        assert read_info(path).slice_id == token and list(path.parent.iterdir()) == [path]
    assert await engine.reclaim(memory) == 0
    snapshot = tmp_path / "snapshot"
    await snapshot_graph(store, snapshot)
    assert token not in snapshot.read_text()
    if when == "lost_ack":
        await memory.reset()
        await memory.setup()
    else:
        await memory.wipe(Scope.workspace(), keep_workbench=False)
    jobs = [{"id": "forget:sam"}]
    await store.write(S.RELEASE, {"jobs": jobs, "token": "wrong"})
    assert await _publishers(store) == [token]
    with pytest.raises(ConflictError):
        await memory.forget(Scope("sam"))
    # Publisher and worker have both stopped. Only its token can be removed.
    await store.write(S.RELEASE, {"jobs": jobs, "token": token})
    await memory.forget(Scope("sam"))
    assert not await _publishers(store) and (await _sam_job(store))["generation"] == 1


@pytest.mark.parametrize("change", ["origin", "last_chunk"])
async def test_publication_validates_all_guards_before_marking(store, config, tmp_path, monkeypatch, change):
    memory = await server(store, config)
    peer = await server(store, config)
    guarded = store.write_guarded
    path = tmp_path / "out" / "slice"
    users = [f"u{i}" for i in range(1000)] + ["sam"]

    async def intervene(guards, ops):
        if ops[0][0] == S.MARK:
            assert [len(p["jobs"]) for _, p in guards[1:]] == [1000, 1]
            if change == "origin":
                await store.write("MATCH (o:PipelineMeta {id:'store', workspaceId:''}) DELETE o", {})
            else:
                await peer._forget.start_erasure("sam", dict(at=NOW, reason="user_request", by=None, by_kind=None))
        await guarded(guards, ops)

    monkeypatch.setattr(store, "write_guarded", intervene)
    grants = grants_user_agent("sam", "desk") + (Grant("user:*", "write"),)
    with pytest.raises(VisibilityError):
        await session(memory, grants).slices.export(path=path, users=users, budget=SliceBudget(0, 0))
    assert not list(path.parent.iterdir())
    assert not await _publishers(store, users[0]) and not await _publishers(store)


async def test_named_export_requires_writable_guarded_store(store, config, tmp_path):
    from support.recording import RecordingStore
    from support.scale_metrics import MeteredStore

    source = await server(store, config)
    wrapped = MeteredStore(store)
    wrapped.read_only = True
    path = tmp_path / "out" / "slice"
    for memory, error in (
        (Memory(store, config=source.config, read_only=True), ReadOnlyError),
        (Memory(wrapped, config=source.config), ReadOnlyError),
        (Memory(RecordingStore(store), config=source.config), StoreError),
    ):
        await memory.setup()
        with pytest.raises(error):
            await session(memory).slices.export(path=path, users=["sam"])
        assert not path.parent.exists()
        result = await session(memory).slices.export(path=tmp_path / "unnamed")
        assert result.complete and not result.users


async def test_published_skill_does_not_export_private_grounding(store, config, tmp_path):
    from support.skill_scenarios import draft_skill
    from neo4j_agent_memory.stores import RelateStore

    memory, skill, trace_ids = await draft_skill(
        store, config, agent="a", conversations=("private-first", "private-second"),
    )
    workspace = Scope.workspace()
    context = SessionContext("export", "", "a", memory.origin, Principal("a", "agent"),
                             grants_user_agent("unrelated", "a"))
    export = memory.session(context).slices.export
    path = tmp_path / "skills"
    await export(path=path)
    assert skill not in path.read_text()
    await memory.skills.publish(workspace, skill, audience="workspace")
    await export(path=path)
    rows = read(path)[1]
    assert any("SkillVersion" in row.get("labels", ()) for row in rows)
    assert not any(i in path.read_text() for i in trace_ids)
    assert "provenanceJson" not in path.read_text() and "leaderTraceId" not in path.read_text()
    cache = Memory(await RelateStore.open(tmp_path / "skills.rl"), clock=memory._now,
                   config=memory.config.with_values({"local.enabled": True}))
    try:
        await cache.setup()
        await cache.slices.apply(path)
        published = await cache.skills.get(Scope("unrelated", agent_id="a"), skill)
        assert published.steps == ("Do search.", "Do book.") and not published.grounding
    finally:
        await cache.close()


async def test_shared_content_only_names_readable_source_runs(store, config, tmp_path):
    memory = await server(store, config)
    private = Scope("sam", "private-source-run", agent_id="desk", team_id="red")
    released = await memory.long_term.add_fact(private, "One", "is", "public", level="agent")
    team = await memory.long_term.add_fact(private, "Two", "is", "shared", level="team")
    assert (await memory.review.release(Scope.workspace(), [released.id], by="reviewer")).released == (released.id,)
    path = tmp_path / "slice"
    for users in ([], ["sam"]):
        await session(memory).slices.export(path=path, users=users)
        _, rows = read(path)
        facts = {row["key"]: row["props"] for row in rows if "Fact" in row.get("labels", ())}
        assert facts.keys() == {released.id, team.id}
        assert all(fact.get("conversationId") == (private.conversation_id if users else None)
                   for fact in facts.values())
        assert (private.conversation_id in path.read_text()) == bool(users)


async def test_reassigned_statement_requires_named_user_on_export_and_apply(store, config, tmp_path):
    from support.sync_cases import local_cache
    from test_runs_assign import matching_runs

    memory = await matching_runs(store, config)
    await memory.runs.assign(Scope.workspace(), ["r2"], "b")
    path = tmp_path / "slice"
    cache = await local_cache(config, tmp_path / "moved.rl", clock=memory._now)
    try:
        for user in ("u2", "u3"):
            grants = grants_user_agent(user, "b")
            await memory.slices.export("b", principal=Principal("b", "agent"), grants=grants,
                                       users=[user], path=path)
            statements = [r["props"] for r in read(path)[1] if "Statement" in r.get("labels", ())]
            assert {s["text"] for s in statements} == ({"Delta is open", "Build now"} if user == "u2" else set())
            assert all(s["boundUserId"] == user for s in statements)
            await cache.slices.apply(path)
            facts = await cache.long_term.search_facts(Scope(user, agent_id="b"), "Delta")
            assert [h.item.text for h in facts.hits] == (["Delta is open"] if user == "u2" else [])
    finally:
        await cache.close()


async def test_literal_pull_users_precede_store_and_remote_access(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory.remote import PullRequest
    from support.recording import dump
    from support.sync_cases import local_cache

    memory = await server(store, config)
    before = await dump(store)
    assert PullRequest(("user:V", "旅 行"), pinned=("p*n",)).users == ("user:V", "旅 行")
    with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
        PullRequest.from_dict({"users": ["ok", "x*"]})
    with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
        await session(memory).slices.export(path=tmp_path / "out", users=["x*"])
    assert await dump(store) == before
    async with await local_cache(config, tmp_path / "cache.rl", outbox=True) as cache:
        monkeypatch.setattr(cache.store, "read", lambda *args: pytest.fail("read for invalid pull"))
        with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
            await cache.slices.pull(None, users=["*"])


async def test_workspace_export_cost_follows_budget(store, config, tmp_path):
    import tracemalloc

    from neo4j_agent_memory._slice_queries import PAGE
    from neo4j_agent_memory.spaces import grants_agent_wide
    from support.scale_metrics import MeteredStore

    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"embedding.dimensions": 128}))
    await memory.agents.create(Scope.workspace(), "desk", name="Desk", criteria=["one"])
    path = tmp_path / "selection"
    export = session(memory, grants_agent_wide("desk")).slices.export
    budget = SliceBudget(100, 2_000_000)
    rows = []
    peaks = []
    start = 0
    for count in (500, 5000):
        await store.write(
            "UNWIND range($start,$last) AS i WITH 'key-' + toString(i) AS k "
            "CREATE (:Entity {id:k, key:k, space:'org:', embedding:$vector})",
            {"start": start, "last": count - 1, "vector": [i / 128 for i in range(128)]})
        start = count
        meter.reset()
        tracemalloc.start()
        try:
            info = await export(path=path, budget=budget)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        header, _ = read(path)
        assert header["budgetedNodes"] == budget.max_items
        rows.append(meter.rows)
        peaks.append(peak)
        outside = info.nodes - budget.max_items + info.relationships
        assert meter.rows <= budget.max_items + PAGE + outside
        assert max(max(lengths) for lengths in meter.list_lengths.values()) <= 1000
        # Allow decoded Python floats, driver buffers, file encoding and one page.
        size = path.stat().st_size
        assert peak < 16 * size * (budget.max_items + PAGE) / budget.max_items
        print(count, "rows", meter.rows, "peak", peak, "bytes", size, "keys", meter.list_lengths)
    assert rows[0] == rows[1]
    assert peaks[1] < 2 * peaks[0]


async def test_dense_workspace_export_skips_review_edges_and_releases_vectors(store, config, tmp_path, monkeypatch):
    import tracemalloc

    from neo4j_agent_memory import _slice_queries
    from neo4j_agent_memory.testing import ScriptedEmbedder
    from support.scale_metrics import MeteredStore
    from support.scale_seed import WIDTH
    from test_review_queue import pair_row, seed_pairs

    # Exercise eight pages without adding the full scale workload to every test run.
    monkeypatch.setattr(_slice_queries, "PAGE", 16)
    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"embedding.dimensions": WIDTH}))
    await seed_pairs(store, [pair_row(i, NOW) for i in range(64)])
    vector = ScriptedEmbedder(WIDTH).embed_query(" ".join(f"token0-{i}" for i in range(WIDTH)))
    await store.write("MATCH (e:Entity) SET e.embedding=$v, e.nameEmbedding=$v", {"v": vector})
    path = tmp_path / "dense"
    export = session(memory, grants_user_agent("sam", "desk")).slices.export
    meter.reset()
    tracemalloc.start()
    try:
        info = await export(path=path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info.nodes == 128 and not info.relationships
    assert meter.statements <= 32 and meter.rows == info.nodes + 1
    assert peak < 2 * path.stat().st_size
    header, records = read(path)
    assert header["budgetedNodes"] == len(records) == info.nodes
    for row in records:
        assert row["props"]["embedding"] == row["props"]["nameEmbedding"] == vector


async def test_explicitly_allowed_review_type_is_charged_and_exported(store, config, tmp_path):
    from neo4j_agent_memory._slice_format import encoded
    from support.scale_metrics import MeteredStore
    from test_review_queue import pair_row, seed_pairs

    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"long_term.allowed_relations": ("SAME_AS",)}))
    await seed_pairs(store, [pair_row(1, NOW, id="custom")])
    path = tmp_path / "custom"
    export = session(memory).slices.export
    await export(path=path)
    header, records = read(path)
    assert header["budgetedBytes"] == sum(len(encoded(row)) for row in records)
    assert records[-1]["type"] == "SAME_AS" and records[-1]["props"] == {"id": "custom"}
    info = await export(path=path, budget=SliceBudget(2, header["budgetedBytes"] - 1))
    assert info.nodes == 1 and not info.relationships
    # A custom type beyond the parameter limit must still be found.
    types = tuple(f"CUSTOM_{i}" for i in range(1000)) + ("SAME_AS",)
    memory.config = memory.config.with_values({"long_term.allowed_relations": types})
    meter.reset()
    await export(path=path)
    assert read(path)[1] == records
    assert all(max(lengths) <= 1000 for lengths in meter.list_lengths.values())


async def test_export_chunks_user_pin_source_and_link_keys(store, config, tmp_path):
    from support.scale_metrics import MeteredStore

    users = [f"u{i}" for i in range(1001)]
    pins = [f"absent-{i}" for i in range(1001)]
    grants = grants_user_agent("sam", "desk") + (Grant("user:*", "write"),)
    meter = MeteredStore(store)
    memory = await server(meter, config)
    await store.write("UNWIND $users AS u CREATE (:Message {id:u, space:'user:' + u, agentId:'desk'})",
                      {"users": users})
    await store.write(
        "CREATE (:Reflection {space:'agent:desk', userId:'u1000', id:'owned', sourceIds:$ids}) "
        "CREATE (:Reflection {space:'agent:desk', id:'common'}) "
        "CREATE (:Entity {space:'org:', key:'a', id:'a', salience:17}) "
        "WITH 1 AS x MATCH (m:Message {id:'u1000'}) CREATE (m)-[:MENTIONS]->(:Entity {space:'org:', key:'z', id:'z'})",
        {"ids": pins})
    meter.reset()
    path = tmp_path / "chunked"
    info = await session(memory, grants).slices.export(path=path, users=users, pinned=pins, budget=SliceBudget(1, 1000))
    assert info.nodes == 1004 and info.withdrawn == tuple(pins)
    header, records = read(path)
    assert header["budgetedNodes"] == 1 and records[0]["key"] == "z"
    assert info.relationships == 1
    assert all(max(lengths) <= 1000 for lengths in meter.list_lengths.values())
    assert meter.list_lengths["jobs"] == [1000, 1] * 3  # guard, register and release
    for name in ("refs", "ids", "spaces", "boundUsers", "targets", "keys", "runs"):
        assert max(meter.list_lengths[name]) == 1000


async def test_non_workspace_limit_refuses_without_changing_the_file(store, config, tmp_path):
    from neo4j_agent_memory import ConfigError, LocalStoreError

    with pytest.raises(ConfigError):
        config.with_values({"slices.max_non_workspace_items": 0})
    path = tmp_path / "limited"
    grants = grants_user_agent("sam", "desk")
    kwargs = dict(path=path, users=["sam"], budget=SliceBudget(0, 0))
    memory = await server(store, config)
    await memory.remember(A, [{"role": "user", "content": "first"}])
    expected = await session(memory, grants).slices.export(**kwargs)
    assert expected.nodes == 2
    original = read(path)[1]
    limited = await server(store, config.with_values({"slices.max_non_workspace_items": expected.nodes}))
    await limited.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
    assert read(path)[1] == original
    before = path.read_bytes()
    await limited.remember(A, [{"role": "user", "content": "one more"}])
    with pytest.raises(LocalStoreError, match="slices.max_non_workspace_items"):
        await limited.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
    assert path.read_bytes() == before
    with pytest.raises(LocalStoreError, match="fewer users"):
        await session(limited, grants).slices.export(path=tmp_path / "new", users=["sam"])
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("source,target", [("a", "b"), ("b", "a")])
async def test_parallel_links_across_pages(store, config, tmp_path, monkeypatch, source, target):
    from uuid import UUID

    from support.sync_cases import local_cache

    memory = await server(store, config)
    nodes = [dict(t="node", labels=["Entity"], key=k,
                  props=dict(id=k, key=k, space="org:", identifier=str(UUID(int=i)), rev="v1", parentRevs=[]))
             for i, k in enumerate(("a", "b"), 1)]
    await store.write("UNWIND $rows AS row CREATE (n:Entity) SET n=row.props", {"rows": nodes})

    # The later root b has a self-loop and links in both directions. Charge
    # the parallel edges on the incoming seek in one case and outgoing in the other.
    edges = [(source, target, "x", "one"), (source, target, "y", "second"), (source, target, "z", "the longest"),
             (target, source, "reverse", "back"), ("b", "b", "loop", "self")]
    links = [dict(t="rel", sourceLabel="Entity", targetLabel="Entity", source=a, target=b, type="RELATED_TO",
                  props=dict(id=key, predicate=predicate, sourceMessages=[]))
             for a, b, key, predicate in sorted(edges)]
    await store.write(
        "UNWIND $rows AS row MATCH (a:Entity {id:row.source}), (b:Entity {id:row.target}) "
        "CREATE (a)-[r:RELATED_TO]->(b) SET r=row.props, r.private='hidden', r.sourceMessages=['private']",
        {"rows": links})

    original = memory._read

    async def change_traversal(query, params):
        if "targets" in params:
            # Flip the traversal within each pair before the query's own page
            # ordering. Without the latter the two-row pages return x,y,x.
            direction = "DESC" if params["skip"] else "ASC"
            query = query.replace("RETURN a.id AS source",
                                  f"WITH a,b,r ORDER BY a.id,b.id,r.id {direction} RETURN a.id AS source")
        return await original(query, params)

    monkeypatch.setattr(memory, "_read", change_traversal)
    export = session(memory).slices.export
    expected = nodes + links
    size = sum(len(_slice_format.encoded(row)) for row in expected)
    path = tmp_path / "parallel"
    for page in (S.PAGE, 2):
        monkeypatch.setattr(S, "PAGE", page)
        await export(path=path, budget=SliceBudget(2, size))
        header, records = read(path)
        assert records == expected
        assert header["budgetedNodes"] == 2 and header["budgetedBytes"] == size
    async with await local_cache(config, tmp_path / "cache.rl") as cache:
        applied = await cache.slices.apply(path)
        assert applied.relationships == len(links)

    await export(path=path, budget=SliceBudget(2, size - 1))
    header, records = read(path)
    assert records == nodes[:1]
    assert header["budgetedNodes"] == 1 and header["budgetedBytes"] == len(_slice_format.encoded(nodes[0]))


async def test_ordered_pages_match_eager_export(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import _slice_queries
    from support.slice_oracle import eager, sample

    memory = await server(store, config)
    graph = await sample(memory)
    monkeypatch.setattr(_slice_queries, "PAGE", 3)  # Cross tier, child, edge and keyset page boundaries.
    grants = grants_user_agent("sam", "desk") + (Grant("team:*", "read"),)
    path = tmp_path / "comparison"
    original = memory._read

    async def check_projection(query, params):
        if params.get("spaces") == ["user:sam"] and "AS props" in query and not vectors:
            assert "properties(n)" not in query and "embedding" not in query.lower()
        return await original(query, params)

    monkeypatch.setattr(memory, "_read", check_projection)
    edge = eager(graph, memory.origin, SliceBudget(4, 100_000), (), False)[0]["budgetedBytes"]
    for i, (items, size, pins) in enumerate((
        (0, 0, ("previous", "not-found", "draft", "bound")),
        (3, 100_000, ("public-e2-Entity", "unmarked", "expired")),
        (4, edge-1, ()), (4, edge, ()), (11, 100_000, ("sk", "unknown")),
        (18, 100_000, ()), (100, 100_000, ("e4",)),
    )):
        budget = SliceBudget(items, size)
        for vectors in (False, True):
            kwargs = dict(users=["sam"], path=path, budget=budget, pinned=pins, personal_vectors=vectors)
            if vectors:
                await memory.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
            else:
                await session(memory, grants).slices.export(**kwargs)
            header, records = read(path)
            for field in ("issuedAt", "expiresAt", "sliceId"):
                del header[field]
            expected, ordered = eager(graph, memory.origin, budget, pins, vectors)
            assert header == expected, (i, vectors)
            assert records == ordered, (i, vectors)


async def test_first_oversized_group_stops_at_one_extra_child(store, config, tmp_path):
    from support.scale_metrics import MeteredStore

    meter = MeteredStore(store)
    memory = await server(meter, config)
    await store.write(
        "CREATE (e:Entity {id:'wide',key:'wide',space:'org:',salience:10}), "
        "(:Entity {id:'small',key:'small',space:'org:'}) WITH e "
        "UNWIND range(1,500) AS i CREATE (:Statement:Fact {id:toString(i),space:'org:'})-[:ABOUT]->(e)", {})
    meter.reset()
    path = tmp_path / "fan-out"
    info = await session(memory).slices.export(path=path, budget=SliceBudget(4, 10_000))
    assert info.nodes == 0 and read(path)[1] == []
    # Schema, two ranked entities, four claims. The fourth proves overflow.
    assert meter.rows == 7


async def test_pinned_forwarding_stops_on_broken_hidden_and_cyclic_hops(store, config, tmp_path):
    memory = await server(store, config)
    await store.write(
        "UNWIND $rows AS row CREATE (:Entity {id:row.id, identifier:'public-' + row.id, key:row.id, "
        "space:row.space, mergedInto:row.target, description:'private'})",
        {"rows": [dict(id=key, space=space, target=target) for key, space, target in (
            ("a", "org:", "b"), ("b", "org:", "a"), ("c", "org:", "missing"),
            ("d", "org:", "other"), ("other", "user:lee", "live"), ("live", "org:", None),
        )]})
    path = tmp_path / "cycles"
    pins = ("public-d", "a", "public-c", "other")
    info = await session(memory).slices.export(path=path, pinned=pins, budget=SliceBudget(0, 0))
    assert info.withdrawn == pins
    assert read(path)[1] == [dict(t="withdrawn", id=pin) for pin in pins]
