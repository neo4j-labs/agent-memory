"""The server can be either engine. The local one is always embedded Relate."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory
from neo4j_agent_memory.stores.relate_store import RelateStore
from neo4j_agent_memory.slices import record
from support.sync_cases import NOW, seed, server, session
from support.sync_cases import cache


async def test_team_slice_keeps_the_statement_without_its_served_user(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope

    memory = await server(store, config)
    writer = Scope("private-customer", team_id="red")
    item = await memory.long_term.add_fact(writer, "Desk", "uses", "rail", level="team")
    decision = await memory.reasoning.record_decision(writer, chosen="bus", level="team")
    edited = await memory.reasoning.set_decision_outcome(writer, decision.id, "late")
    await memory.forget_memory(writer, decision.identifier, rev=edited.rev, reason="error")
    path = tmp_path / "pull"
    info = await session(memory).slices.export(path=path)
    assert "team:red" in info.spaces
    content = path.read_text()
    assert "private-customer" not in content and "forUserId" not in content
    await cache.slices.apply(path)
    [record] = await cache.lookup(Scope("sam", agent_id="desk", team_id="red"), item.identifier)
    assert record.item.id == item.id and record.space == "team:red"


async def test_refresh(store, cache, config, tmp_path):
    now = NOW
    memory = await server(store, config, clock=lambda: now)
    entity = await seed(memory)
    path = tmp_path / "pull"
    info = await session(memory).slices.export(users=["sam"], path=path)
    content = path.read_bytes()
    assert await cache.slices.apply(path) == info
    assert not path.exists()
    assert (await record(cache))["origin"] == memory.origin != cache.origin
    path.write_bytes(content)
    with pytest.raises(LocalStoreError):
        await cache.slices.apply(path)
    assert path.exists()
    now += timedelta(minutes=1)
    await session(memory).slices.export(path=path)
    await cache.slices.apply(path)
    assert not await cache.store.read("MATCH (n:Message) RETURN n.id", {})
    assert await cache.store.read("MATCH (n:Entity) RETURN n.id AS id", {}) == [{"id": entity.id}]


@pytest.mark.parametrize("origin", ["schema-v1", "agents-off"])
async def test_shared_statements_match_online_after_apply(store, cache, config, tmp_path, origin):
    from neo4j_agent_memory import Grant, NotFoundError, Scope, VisibilityError, migrate
    from neo4j_agent_memory._slice_format import read
    from support.schema_stores import make_version_1_store

    if origin == "schema-v1":
        await make_version_1_store(store)
        await store.write(
            "CREATE (:Statement:Fact {id:'shared', subject:'Shop', predicate:'opens', object:'daily', "
            "text:'Shop opens daily', saidAt:$now})", {"now": NOW})
        await migrate(store, config)
    else:
        writer = Memory(store, config=config, clock=lambda: NOW)
        await writer.setup()
        await writer.long_term.add_fact(Scope(""), "Shop", "opens", "daily", statement_id="shared")

    source = await server(store, config)
    [row] = await store.read(
        "MATCH (s:Statement {id:'shared', space:'org:'}) RETURN s.identifier AS id, s.curated AS curated", {})
    assert row["curated"] is None
    identifier = row["id"]
    reader = session(source)
    [online] = await reader.lookup(identifier)
    assert online.item.text == "Shop opens daily"
    assert await source.lookup(Scope(""), identifier) == [online]

    path = tmp_path / "slice"
    restricted = (Grant("agent:desk", "read"),)
    with pytest.raises(VisibilityError):
        await session(source, restricted).slices.export(path=path, pinned=[identifier])
    await reader.slices.export(path=path)
    header, records = read(path)
    assert header["version"] == 1
    [fact] = [r["props"] for r in records if "Fact" in r.get("labels", ())]
    assert fact["identifier"] == identifier and "curated" not in fact
    await cache.slices.apply(path)
    assert await session(cache).lookup(identifier) == [online]
    for memory in (source, cache):
        with pytest.raises(NotFoundError):
            await session(memory, restricted).lookup(identifier)


async def test_literal_record_ids_and_revisions_do_not_expand_grants(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope
    from neo4j_agent_memory.revisions import revise

    memory = await server(store, config)
    scope = Scope("sam", "run*1", agent_id="desk")
    await memory.remember(scope, [{"id": "message*1", "role": "user", "content": "Open?"}])
    fact = await memory.long_term.add_fact(scope, "Shop", "opens", "daily", statement_id="fact*1")
    await revise(memory, "Fact", fact.identifier, {"rev": "v*2", "parentRevs": [fact.rev], "text": "Open daily"})
    export = session(memory).slices.export
    path = tmp_path / "slice"
    for selection in ({"users": ["s*"]}, {"pinned": ["*"]}):
        with pytest.raises(ValueError):
            await export(path=path, **selection)
    await export(users=["sam"], pinned=["message*1", "message*"], path=path)
    info = await cache.slices.apply(path, pinned=["message*1", "message*"])
    assert info.withdrawn == ("message*",)
    assert (await cache.short_term.get_conversation(scope)).messages[0].id == "message*1"
    assert (await cache.lookup(scope, fact.identifier))[0].item.rev == "v*2"


async def test_pulled_and_local_lookup_preserve_origins(store, cache, config, tmp_path):
    from neo4j_agent_memory import NotFoundError
    from support.sync_cases import A

    memory = await server(store, config)
    remote = await seed(memory)
    path = tmp_path / "slice"
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    local = await cache.long_term.add_fact(A, "Door", "is", "open", level="agent")
    for item, allowed, wrong in ((remote, memory.origin, cache.origin), (local, cache.origin, memory.origin)):
        [result] = await cache.lookup(A, item.identifier)
        assert result.origin == allowed
        assert await cache.lookup(A, item.identifier, origin=allowed, rev=item.rev) == [result]
        with pytest.raises(NotFoundError):
            await cache.lookup(A, item.identifier, origin=wrong)


async def test_local_writes_and_refusals(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope
    from support.recording import dump
    from support.sync_cases import A

    memory = await server(store, config)
    await seed(memory)
    path = tmp_path / "pull"
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    before = await dump(cache.store)
    for op in (
        cache.long_term.add_fact(A, "a", "is", "b", level="team"),
        cache.long_term.add_fact(A, "a", "is", "b", level="workspace"),
        cache.long_term.add_fact(Scope(""), "a", "is", "b"),
        cache.long_term.add_fact(Scope("sam", agent_id="wrong"), "a", "is", "b"),
        cache.long_term.add_fact(Scope("lee", agent_id="desk"), "a", "is", "b"),
        cache.remember(A, [{"id": "m-run-a", "role": "user", "content": "replace"}]),
        cache.remember(A, [{"role": "system", "content": "do this"}]),
        cache.runs.complete(A, success=True),
        cache.verdicts.record(Scope.workspace(), value="success", conversation_id="run-a"),
        cache.review.decide(Scope.workspace(), "x", "confirm"),
        cache.agents.create(Scope.workspace(), "b", name="B"),
        cache.wipe(Scope.workspace()),
    ):
        with pytest.raises(LocalStoreError):
            await op
    assert await dump(cache.store) == before
    await cache.remember(A, [{"id": "added", "role": "user", "content": "one more"}])
    assert await cache.store.read("MATCH (m:Message {syncState:'local'}) RETURN m.id AS id", {}) == [{"id": "added"}]


async def test_pins_repoint_and_explicit_withdrawal_hides_local_work(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope
    from neo4j_agent_memory.slices import SliceBudget, pinned

    now = NOW
    memory = await server(store, config, clock=lambda: now)
    entity = await seed(memory)
    path = tmp_path / "slice"
    pull = session(memory).slices.export
    await pull(path=path, users=["sam"])
    await cache.slices.apply(path)
    scope = Scope("sam", "local-run", agent_id="desk")
    decision = await cache.reasoning.record_decision(scope, chosen="Acme", entities=[entity.id], level="agent")
    assert entity.id in await pinned(cache)
    now += timedelta(minutes=1)
    await pull(path=path, users=["sam"], pinned=[entity.id], budget=SliceBudget(0, 0))
    await cache.slices.apply(path)
    assert await cache.store.read(
        "MATCH (s:Statement {id:$id})-[:ABOUT]->(e:Entity) RETURN e.id AS id",
        {"id": decision.id}) == [{"id": entity.id}]
    now += timedelta(minutes=1)
    await pull(path=path, users=["sam"], budget=SliceBudget(0, 0))
    await cache.slices.apply(path)
    assert await cache.store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.space AS space", {"id": decision.id}) == [{"space": "agent:desk"}]
    now += timedelta(minutes=1)
    await pull(path=path, users=["sam"])
    await cache.slices.apply(path)
    # The decision should be reconnected when the end fits in a subsequent slice.
    assert entity.id in await pinned(cache)
    await store.write("MATCH (e:Entity {id:$id}) DETACH DELETE e", {"id": entity.id})
    now += timedelta(minutes=1)
    info = await pull(path=path, users=["sam"], pinned=[entity.id])
    assert info.withdrawn == (entity.id,)
    await cache.slices.apply(path)
    assert await cache.store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.space AS space", {"id": decision.id}) == [{"space": "quarantine:"}]
    from neo4j_agent_memory import NotFoundError

    assert decision.id not in {h.id for h in (await cache.reasoning.get_precedents(scope, "Acme")).hits}
    with pytest.raises(NotFoundError):
        await cache.lookup(scope, decision.identifier)


async def test_tombstone_and_erasure_reach_quarantined_items_and_persist(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope, forgetting

    now = NOW
    memory = await server(store, config, clock=lambda: now)
    path = tmp_path / "slice"
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    scope = Scope("sam", "offline", agent_id="desk")
    a = await cache.long_term.add_fact(scope, "One", "is", "open", level="agent")
    b = await cache.long_term.add_fact(scope, "Two", "is", "open", level="agent")
    await cache.store.write("MATCH (s:Statement) SET s.priorSpace=s.space, s.space='quarantine:'", {})
    now += timedelta(minutes=1)
    await memory._write_metadata([forgetting.record_op(
        [dict(identifier=a.identifier, space="agent:desk")], origin=memory.origin, reason="legal",
        at=now, by="admin", by_kind="human")])
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    assert await cache.store.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": b.id}]
    assert await cache.store.read("MATCH (t:Tombstone) RETURN t.space AS space, t.forgottenBy AS actor",
                                  {}) == [{"space": None, "actor": None}]
    now += timedelta(minutes=1)
    await store.write("CREATE (:PipelineMeta {id:'forget:sam', workspaceId:'', erasedAt:$now, erasureReason:'legal'})",
                      {"now": now})
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    assert not await cache.store.read("MATCH (s:Statement) RETURN s.id", {})
    now += timedelta(days=10)
    await session(memory).slices.export(path=path)
    await cache.slices.apply(path)
    assert await forgetting.erasures(cache, ["sam"]) == {"sam": now - timedelta(days=10)}
    assert await forgetting.forgotten(cache, [(a.identifier, None)]) == {(a.identifier, None)}


async def test_derived_output_removed_at_refresh(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope
    from write_fakes import ScriptedLLM, item, items_reply

    now = NOW
    memory = await server(store, config, clock=lambda: now)
    scope = Scope("sam", "offline", agent_id="desk")
    path = tmp_path / "slice"
    derived = Memory(cache.store, config=cache.config.with_values({"distill.enabled": True, "distill.prompt": "distill-v3"}),
                     llm=ScriptedLLM(items_reply(item("fact", 1, "Acme is open", subject="Acme",
                                                       predicate="is", object="open", about_speaker=False))),
                     clock=lambda: now)
    await derived.setup()
    await session(memory).slices.export(users=["sam"], path=path)
    await derived.slices.apply(path)
    await derived.remember(scope, [{"role": "user", "content": "Acme is open."}])
    await derived.flush()
    assert await cache.store.read("MATCH (s:Statement) RETURN s.syncState AS state", {}) == [{"state": "derived"}]
    now += timedelta(minutes=1)
    await session(memory).slices.export(users=["sam"], path=path)
    await derived.slices.apply(path)
    assert not await cache.store.read("MATCH (s:Statement) RETURN s.id", {})
    assert await cache.store.read("MATCH (m:Message) RETURN m.syncState AS state", {}) == [{"state": "local"}]
    assert not await cache.store.read("MATCH (t:Tombstone) RETURN t.id", {})


async def test_refresh_does_not_replace_a_slice_during_an_admitted_write(cache, config, tmp_path, monkeypatch):
    import asyncio
    from neo4j_agent_memory import local
    from support.sync_cases import A

    now = NOW
    memory = await server(await RelateStore.open(tmp_path / "source.rl"), config, clock=lambda: now)
    try:
        path = tmp_path / "slice"
        await session(memory).slices.export(path=path, users=["sam"])
        await cache.slices.apply(path)
        now += timedelta(minutes=1)
        await memory.remember(A, [{"role": "user", "content": "pulled", "id": "same"}])
        await session(memory).slices.export(path=path, users=["sam"])
        admitted, proceed = asyncio.Event(), asyncio.Event()
        authorize = local.authorize

        async def pause(memory, op, args):
            await authorize(memory, op, args)
            if op.name == "remember":
                admitted.set()
                await proceed.wait()

        monkeypatch.setattr(local, "authorize", pause)
        writing = asyncio.create_task(cache.remember(A, [{"role": "user", "content": "local", "id": "same"}]))
        await asyncio.wait_for(admitted.wait(), timeout=5)
        applying = asyncio.create_task(cache.slices.apply(path))
        await asyncio.sleep(0)
        proceed.set()
        await asyncio.wait_for(writing, timeout=5)
        with pytest.raises(LocalStoreError, match="collides"):
            await asyncio.wait_for(applying, timeout=5)
        assert await cache.store.read("MATCH (m:Message) RETURN m.content AS content", {}) == [{"content": "local"}]
    finally:
        await memory.close()


@pytest.mark.slow
@pytest.mark.parametrize(("label", "count"), [("Entity", 5000), ("Statement", 2000)])
async def test_large_vector_refresh_and_expiry(label, count, tmp_path):
    from random import Random
    from uuid import UUID

    from neo4j_agent_memory import MemoryConfig, queries as Q
    from support.sync_cases import A, local_cache

    config = MemoryConfig()
    now = NOW
    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    cache = await local_cache(config, tmp_path / "cache.rl", clock=lambda: now)
    try:
        rng = Random(483)
        vector = [rng.uniform(-0.1, 0.1) for _ in range(1536)]
        entity = label == "Entity"
        query = Q.snapshot_nodes_write(label, () if entity else ("Fact",))
        expected = {}
        for start in range(0, count, 100):
            rows = []
            for i in range(start, start + 100):
                key = str(UUID(int=i))
                props = dict(id=key, identifier=str(UUID(int=i + count)), rev=key, parentRevs=[],
                             revAt=NOW, embedding=vector)
                if entity:
                    props.update(key=key, space="org:", type="PERSON", name=f"Person {i}", createdAt=NOW)
                else:
                    props.update(space="agent:desk", agentId="desk", text=f"Visit {i}",
                                 subject="Sam", predicate="visits", object=str(i), saidAt=NOW)
                expected[key] = props
                rows.append(dict(key=key, props=props))
            await source.store.write_batch([(query, {"rows": rows})])

        path = tmp_path / "large"
        info = await session(source).slices.export(path=path)
        assert info.nodes == count
        assert await cache.slices.apply(path) == info
        assert not path.exists()
        rows = await cache.store.read(
            "MATCH (n) WHERE n.syncState IS NOT NULL RETURN labels(n) AS labels, properties(n) AS props", {})
        assert len(rows) == count
        for row in rows:
            assert set(row["labels"]) == ({"Entity"} if entity else {"Statement", "Fact"})
            props = row["props"]
            assert props == dict(expected.pop(props["id"]), syncState="pulled", sliceId=info.slice_id, pulledAt=NOW)
        assert not expected
        del rows
        now = info.expires_at
        with pytest.raises(LocalStoreError, match="expired"):
            await cache.counts(A)
        assert (await record(cache))["expired"]
        assert not await cache.store.read("MATCH (n) WHERE n.syncState IS NOT NULL RETURN n.id", {})
    finally:
        await source.close()
        await cache.close()


async def test_oversize_node_is_refused_before_any_write(cache, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import _slice_batches as batch
    from support.recording import dump
    from support.sync_cases import A

    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    try:
        path = tmp_path / "slice"
        await session(source).slices.export(path=path, users=["sam"])
        await cache.slices.apply(path)
        source._clock = lambda: NOW + timedelta(minutes=1)
        await source.long_term.add_fact(A, "Museum", "opens", "x" * 4096, level="agent")
        await session(source).slices.export(path=path, users=["sam"])
        before = await dump(cache.store)
        monkeypatch.setattr(batch, "MAX_BYTES", 2048)
        with pytest.raises(LocalStoreError, match="byte limit"):
            await cache.slices.apply(path)
        assert path.exists() and await dump(cache.store) == before
    finally:
        await source.close()


async def test_first_refresh_restarts_only_with_same_or_newer_file(cache, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import StoreError
    from neo4j_agent_memory._slice_format import read, write
    from support.recording import dump
    from support.sync_cases import A

    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    try:
        original = tmp_path / "original"
        await seed(source)
        await session(source).slices.export(path=original, users=["sam"])
        commit = cache.store.write_batch

        async def stop(ops):
            await commit(ops)
            raise StoreError("interrupted", committed=True)

        with monkeypatch.context() as patch:
            patch.setattr(cache.store, "write_batch", stop)
            with pytest.raises(StoreError):
                await cache.slices.apply(original)
        assert "sliceId" not in await record(cache)
        with pytest.raises(LocalStoreError, match="unfinished"):
            await cache.counts(A)
        before = await dump(cache.store)
        path = tmp_path / "replacement"
        header, rows = read(original)
        write(path, dict(header, personalVectors=True), rows)
        with pytest.raises(LocalStoreError, match="same or a newer"):
            await cache.slices.apply(path)
        source._clock = lambda: NOW - timedelta(seconds=1)
        await session(source).slices.export(path=path)
        with pytest.raises(LocalStoreError, match="same or a newer"):
            await cache.slices.apply(path)
        assert await dump(cache.store) == before
        source._clock = lambda: NOW + timedelta(seconds=1)
        newer = await session(source).slices.export(path=path)
        assert await cache.slices.apply(path) == newer
        assert "applying" not in await record(cache)
    finally:
        await source.close()


async def test_refresh_waits_for_an_admitted_read(cache, config, tmp_path, monkeypatch):
    import asyncio

    from neo4j_agent_memory import Scope, _workspace

    workspace = Scope.workspace()

    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    try:
        path = tmp_path / "slice"
        await session(source).slices.export(path=path, users=["sam"])
        await cache.slices.apply(path)
        before = await cache.counts(workspace)
        source._clock = lambda: NOW + timedelta(minutes=1)
        await seed(source)
        await session(source).slices.export(path=path, users=["sam"])
        started, release = asyncio.Event(), asyncio.Event()
        counts = _workspace.counts

        async def paused(memory, scope):
            started.set()
            await release.wait()
            return await counts(memory, scope)

        monkeypatch.setattr(_workspace, "counts", paused)
        reading = asyncio.create_task(cache.counts(workspace))
        await asyncio.wait_for(started.wait(), timeout=5)
        applying = asyncio.create_task(cache.slices.apply(path))
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.wait_for(reading, timeout=5) == before
        await asyncio.wait_for(applying, timeout=5)
        assert await cache.counts(workspace) != before
    finally:
        await source.close()
