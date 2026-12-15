"""Authorized pins, legacy personal entities and graph vectors in full refreshes."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant, LocalStoreError, Memory, NotFoundError, Scope, forgetting, keys, migrate
from neo4j_agent_memory._slice_format import read, write
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.slices import SliceBudget, apply, pinned
from neo4j_agent_memory.spaces import grants_user_agent
from support.recording import dump
from support.schema_stores import make_version_1_store
from support.sync_cases import Loopback
from support.sync_cases import cache, pair
from support.sync_cases import A, NOW, seed, server, session


ZERO = SliceBudget(0, 0)


async def test_migrated_personal_entity_follows_its_user_even_outside_budget(store, cache, config, tmp_path):
    await make_version_1_store(store)
    await migrate(store, config)
    source = await server(store, config)
    [original] = await store.read("MATCH (e:Entity {id:'e1'}) RETURN e.identifier AS identifier", {})
    path = tmp_path / "slice"
    export = session(source, grants_user_agent("u1", "desk")).slices.export
    info = await export(path=path, users=["u1"], budget=ZERO, pinned=["e1"])
    assert not info.withdrawn
    await cache.slices.apply(path, pinned=["e1"])
    scope = Scope("u1", agent_id="desk")
    [found] = await cache.lookup(scope, original["identifier"], origin=source.origin)
    assert found.space == "user:u1" and found.item.name == "Robert"
    assert await cache.store.read(
        "MATCH (a:Alias)-[:ALIAS_OF]->(:Entity {id:'e1'}) RETURN a.norm AS norm", {}) == [{"norm": "bob"}]
    source._clock = lambda: NOW + timedelta(minutes=1)
    hidden = await session(source).slices.export(path=path, users=["sam"], budget=ZERO, pinned=["e1"])
    assert hidden.withdrawn == ("e1",)
    assert original["identifier"] not in path.read_text() and "Robert" not in path.read_text()
    await cache.slices.apply(path, pinned=["e1"])
    with pytest.raises(NotFoundError):
        await cache.lookup(scope, original["identifier"])


async def test_graph_vector_dimensions_are_independent_of_text_embeddings(store, cache, config, tmp_path):
    source = await server(store, config)
    entity = await seed(source)
    text = [0.1] * config.embedding.dimensions
    structure = [0.2] * config.structural.dimension
    neighbourhood = [0.3] * config.resolve.structure_dimension
    await store.write(
        "MATCH (m:Message {id:'m-run-a'}), (e:Entity {id:$id}) "
        "SET m.structEmbedding=$structure, m.embedding=$text, e.neighbourhoodEmbedding=$neighbourhood, "
        "e.nameEmbedding=$text", dict(id=entity.id, structure=structure, text=text, neighbourhood=neighbourhood))
    path = tmp_path / "slice"
    export = session(source).slices.export
    await export(path=path, users=["sam"])
    header, rows = read(path)
    assert header["graphDimensions"] == {"neighbourhoodEmbedding": len(neighbourhood)}
    assert all("structEmbedding" not in row.get("props", {}) for row in rows)
    await export(path=path, users=["sam"], personal_vectors=True)
    header, rows = read(path)
    widths = header["graphDimensions"]
    assert widths == {"structEmbedding": len(structure), "neighbourhoodEmbedding": len(neighbourhood)}
    before = await dump(cache.store)
    for invalid in ({}, dict(widths, structEmbedding=True), dict(widths, structEmbedding=513),
                    dict(widths, neighbourhoodEmbedding=len(neighbourhood) - 1), dict(widths, embedding=1)):
        write(path, dict(header, graphDimensions=invalid), rows)
        with pytest.raises(LocalStoreError):
            await cache.slices.apply(path)
        assert await dump(cache.store) == before
    write(path, header, rows)
    await cache.slices.apply(path)
    assert await cache.store.read(
        "MATCH (m:Message {id:'m-run-a'}), (e:Entity {id:$id}) RETURN size(m.structEmbedding) AS s, "
        "size(e.neighbourhoodEmbedding) AS n, size(e.nameEmbedding) AS t", {"id": entity.id}) == [
            {"s": len(structure), "n": len(neighbourhood), "t": len(text)}]


async def test_standalone_budget_exceptions_require_a_locally_known_or_explicit_pin(store, cache, config, tmp_path):
    source = await server(store, config)
    entity = await seed(source)
    path = tmp_path / "slice"
    await session(source).slices.export(path=path, users=["sam"])
    header, rows = read(path)
    header.update(budget={"max_items": 0, "max_bytes": 0}, budgetedNodes=0, budgetedBytes=0)
    write(path, header, rows)
    before = await dump(cache.store)
    for pins in (None, [], ["other"]):
        with pytest.raises(LocalStoreError):
            await apply(cache, path, pinned=pins)
        assert path.exists() and await dump(cache.store) == before
    await session(source).slices.export(path=path, users=["sam"], pinned=[entity.identifier], budget=ZERO)
    await apply(cache, path, pinned=[entity.identifier])
    assert await cache.lookup(A, entity.identifier)


def test_deferred_link_accepts_the_original_shape_without_a_space():
    from neo4j_agent_memory._slice_apply import _HeldLink

    pending = {
        "source": ["Entity"], "lid": "local", "target": ["Entity"], "pid": "pulled",
        "identifier": "remote-identity", "rev": "held-rev", "kind": "KNOWS", "props": {},
    }
    link = _HeldLink.from_local(pending, True)
    assert link.owner == ("Entity", "local")
    assert link.target.space is None
    assert link.deferred == {**pending, "space": None, "outgoing": True}


async def test_merged_pin_redirects_only_authorized_links(store, cache, config, tmp_path):
    source = await server(store, config)
    old = await source.long_term.add_entity(A, "Acme", "organization", description="obsolete description")
    live = await source.long_term.add_entity(A, "Acme Tours", "organization")
    path = tmp_path / "slice"
    export = session(source).slices.export
    await export(path=path, users=["sam"])
    await cache.slices.apply(path)
    decision = await cache.reasoning.record_decision(A, chosen="visit", entities=[old.id], level="agent")
    await source.long_term.merge_duplicate_entities(A, old.id, live.id)
    source._clock = lambda: NOW + timedelta(minutes=1)
    await export(path=path, users=["sam"], budget=ZERO, pinned=[old.id])
    header, rows = read(path)
    [move] = [row for row in rows if row["t"] == "redirect"]
    assert move == {"t": "redirect", "id": old.id, "identifier": old.identifier, "survivor": live.id}
    assert "obsolete description" not in path.read_text()
    assert {row["key"] for row in rows if "Entity" in row.get("labels", [])} == {live.id}
    before = await dump(cache.store)
    for bad in (dict(move, identifier=keys.new_id()), dict(move, survivor=old.id), dict(move, id="unrequested"),
                dict(move, space="org:"), dict(move, identifier=live.identifier)):
        write(path, header, [bad if r is move else r for r in rows])
        with pytest.raises(LocalStoreError):
            await cache.slices.apply(path)
        assert await dump(cache.store) == before
    write(path, header, rows)
    info = await cache.slices.apply(path)
    assert not info.withdrawn and await pinned(cache) == (live.id,)
    assert await cache.store.read(
        "MATCH (s:Statement {id:$id})-[:ABOUT]->(e:Entity) RETURN s.space AS space, e.id AS id",
        {"id": decision.id}) == [{"space": "agent:desk", "id": live.id}]


async def test_unreadable_merge_and_cross_user_redirect_are_refused(store, cache, config, tmp_path):
    source = await server(store, config)
    old = await source.long_term.add_entity(A, "Acme", "organization")
    personal = Memory(store, config=config, clock=lambda: NOW)
    await personal.setup()
    other = await personal.long_term.add_entity(Scope("lee"), "Hidden", "organization")
    path = tmp_path / "slice"
    await session(source).slices.export(path=path, users=["sam"])
    await cache.slices.apply(path)
    await cache.reasoning.record_decision(A, chosen="visit", entities=[old.id])
    source._clock = lambda: NOW + timedelta(minutes=1)
    await store.write("MATCH (e:Entity {id:$id}) SET e.mergedInto=$target", {"id": old.id, "target": other.id})
    info = await session(source).slices.export(path=path, users=["sam"], pinned=[old.id], budget=ZERO)
    assert info.withdrawn == (old.id,) and other.id not in path.read_text() and "Hidden" not in path.read_text()
    grants = grants_user_agent("sam", "desk") + (Grant("user:lee", "write"),)
    await session(source, grants).slices.export(path=path, users=["sam", "lee"], pinned=[old.id], budget=ZERO)
    header, rows = read(path)
    assert [r for r in rows if r["t"] == "withdrawn"] == [{"id": old.id, "t": "withdrawn"}]
    move = dict(t="redirect", id=old.id, identifier=old.identifier, survivor=other.id)
    write(path, header, [move if r["t"] == "withdrawn" else r for r in rows])
    before = await dump(cache.store)
    with pytest.raises(LocalStoreError, match="identity or space"):
        await cache.slices.apply(path)
    assert await dump(cache.store) == before
    # Reusing the old key and UUID cannot move a held edge across spaces either.
    [target] = [r for r in rows if r.get("key") == other.id]
    forged = dict(target, key=old.id, props=dict(target["props"], id=old.id, identifier=old.identifier))
    write(path, header, [forged if r is target else r for r in rows if r["t"] != "withdrawn"])
    with pytest.raises(LocalStoreError, match="held entity changed space"):
        await cache.slices.apply(path)
    assert await dump(cache.store) == before


async def test_merged_pin_reconnects_a_local_relationship_between_pulled_entities(store, config, tmp_path, cache):
    source = await server(store, config)
    old = await source.long_term.add_entity(A, "Acme", "organization")
    live = await source.long_term.add_entity(A, "Acme Tours", "organization")
    city = await source.long_term.add_entity(A, "Venice", "location")
    local = Memory(cache.store, config=cache.config.with_values({"outbox.enabled": True}), clock=lambda: NOW)
    await local.setup()
    path = tmp_path / "slice"
    export = session(source).slices.export
    await export(path=path, users=["sam"])
    await local.slices.apply(path)
    await local.long_term.add_relationship(Scope("sam", "trip", agent_id="desk"), old.id, city.id, "LOCATED_IN")
    pending = await entries(local, ["pending"])
    await source.long_term.merge_duplicate_entities(A, old.id, live.id)
    source._clock = lambda: NOW + timedelta(minutes=1)
    await export(path=path, users=["sam"], budget=ZERO, pinned=await pinned(local))
    await local.slices.apply(path)
    assert await entries(local, ["pending"]) == pending
    assert [e.id for e in await local.long_term.get_related_entities(A, city.id)] == [live.id]
    remote = Loopback(source)
    assert (await local.outbox.push(remote)).applied == 1
    source._clock = lambda: NOW + timedelta(minutes=2)
    await local.slices.pull(remote, users=["sam"])
    assert [e.id for e in await local.long_term.get_related_entities(A, city.id)] == [live.id]


async def test_refresh_erases_unpushed_relationship_on_pulled_endpoints(pair, tmp_path, monkeypatch):
    from neo4j_agent_memory import StoreError, _slice_batches
    from neo4j_agent_memory.slices import saved_links

    local, source, remote = pair
    bob = Scope("bob", "visit", agent_id="desk")
    users = ["sam", "bob", "lee"]
    grants = remote.grants + (Grant("user:bob", "write"), Grant("user:lee", "write"))
    export = session(source, grants).slices.export
    first = await source.long_term.add_entity(bob, "First", "person")
    second = await source.long_term.add_entity(bob, "Second", "person")
    path = tmp_path / "slice"
    await export(path=path, users=users)
    await local.slices.apply(path)
    link = local.long_term.add_relationship
    private = await link(A, first.id, second.id, "KNOWS", properties={"note": "Sam's note"})
    other = await link(bob, second.id, first.id, "WORKS_AT", properties={"since": 2020})
    await local.short_term.add_message(bob, "user", "Bob's message")
    pending = await entries(local, ["pending"])
    await source.forget(Scope("lee"))
    await export(path=path, users=users)
    await local.slices.apply(path)
    assert await entries(local, ["pending"]) == pending
    assert await local.long_term.get_related_entities(bob, first.id, relationship_type="KNOWS") == [second]

    await source.forget(Scope("sam"))
    await export(path=path, users=users)

    async def interrupt(store):
        assert "Sam's note" not in str(await saved_links(local))
        raise StoreError("before eviction", committed=True)

    with monkeypatch.context() as patch:
        patch.setattr(_slice_batches, "evict", interrupt)
        with pytest.raises(StoreError, match="before eviction"):
            await local.slices.apply(path)
    for attempt in range(2):
        if attempt:
            await export(path=path, users=users)
        await local.slices.apply(path)
        assert await entries(local, ["pending"]) == pending[1:]
        assert not await saved_links(local)
        assert not await local.store.read("MATCH (n) WHERE n.pendingLinks IS NOT NULL RETURN n.pendingLinks", {})
        assert await local.store.read(
            "MATCH (c:EntityContribution) RETURN c.entityId AS edge, c.forUserId AS owner", {}) == [
                {"edge": other.id, "owner": "bob"}]
        assert not await local.store.read("MATCH ()-[r {id:$id}]->() RETURN properties(r)", {"id": private.id})
        assert "Sam's note" not in str(await dump(local.store))
        assert await local.long_term.get_entity(bob, first.id) == first
        assert await local.long_term.get_entity(bob, second.id) == second
        assert not await local.long_term.get_related_entities(bob, first.id, relationship_type="KNOWS")
        assert await local.long_term.get_related_entities(bob, second.id, relationship_type="WORKS_AT") == [first]
        assert (await local.short_term.get_conversation(bob)).messages[0].content == "Bob's message"


async def test_refresh_restores_surviving_relationship_properties(pair, tmp_path):
    local, source, remote = pair
    bob = Scope("bob", "visit", agent_id="desk")
    export = session(source, remote.grants + (Grant("user:bob", "write"),)).slices.export
    path = tmp_path / "slice"
    first = await source.long_term.add_entity(bob, "First", "person")
    await export(path=path, users=["sam", "bob"])
    await local.slices.apply(path)
    second = await local.long_term.add_entity(bob, "Second", "person", description="Colleague")
    link = local.long_term.add_relationship
    edge = await link(bob, first.id, second.id, "KNOWS", properties={"since": 2020, "color": "red"})
    pending = await entries(local, ["pending"])
    await local.long_term.add_entity(A, "Second", "person", description="Private description")
    await link(A, first.id, second.id, "KNOWS", properties={"since": None, "color": "blue", "note": "Private"})
    await export(path=path, users=["sam", "bob"], budget=ZERO)
    await local.slices.apply(path)
    assert "Private" in str(await local.store.read(
        "MATCH (e:Entity {id:$id}) RETURN e.pendingLinks AS links", {"id": second.id}))
    await source.forget(Scope("sam"))
    await export(path=path, users=["sam", "bob"])
    await local.slices.apply(path)
    assert await entries(local, ["pending"]) == pending
    assert (await local.long_term.get_entity(bob, second.id)).description == "Colleague"
    assert await local.store.read(
        "MATCH ()-[r:KNOWS {id:$id}]->() RETURN r.since AS since, r.color AS color, r.journalId AS owner",
        {"id": edge.id}) == [dict(since=2020, color="red", owner=pending[-1].id)]
    assert "Private" not in str(await dump(local.store))


async def test_refresh_retires_local_contributions_without_outbox(store, cache, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import StoreError, _slice_batches
    from test_write_extract import Embedder, entities

    now = NOW
    source = await server(store, config, clock=lambda: now)
    bob = Scope("bob", "visit", agent_id="desk")
    export = session(source, grants_user_agent("sam", "desk") + (Grant("user:bob", "write"),)).slices.export
    first = await source.long_term.add_entity(bob, "First", "person")
    second = await source.long_term.add_entity(bob, "Second", "person")
    path = tmp_path / "slice"
    await export(path=path, users=["sam", "bob"])
    cache._clock = lambda: now
    cache.embedder = Embedder()
    await cache.slices.apply(path)
    add = cache.long_term.add_entity
    shared = await add(bob, "Pump", "product", description="Water")
    other = await add(bob, "Valve", "product")
    original = (await entities(cache))["Pump"]["embedding"]
    now += timedelta(minutes=1)
    await add(A, "Pump", "product", description="Private pump")
    sole = await add(A, "Seal", "product", description="Private seal")
    await cache.long_term.add_relationship(A, sole.id, other.id, "KNOWS")
    await add(A, "Cap", "product", description="Private cap")
    legacy = await add(A, "Bolt", "product", description="Unattributed")
    await cache.store.write("MATCH (c:EntityContribution {entityId:$id}) REMOVE c.forUserId", {"id": legacy.id})
    await cache.long_term.add_relationship(A, shared.id, other.id, "KNOWS", properties={"note": "Private note"})
    assert (await entities(cache))["Pump"]["embedding"] != original
    now += timedelta(minutes=1)
    await source.forget(Scope("sam"))
    now += timedelta(minutes=1)
    await add(A, "Cap", "product", description="Later cap")
    await cache.long_term.add_relationship(A, first.id, second.id, "KNOWS", properties={"since": 2026})
    await export(path=path, users=["sam", "bob"])
    # Interrupt after the private support is marked, before the sole owner.
    commit = cache.store.write_batch

    async def interrupt(ops):
        if any("MATCH (n:Entity {" in query and "SET n.syncState='derived'" in query for query, _ in ops):
            raise StoreError("before entity eviction")
        await commit(ops)

    with monkeypatch.context() as patch:
        patch.setattr(_slice_batches, "MAX_ROWS", 1)
        patch.setattr(cache.store, "write_batch", interrupt)
        with pytest.raises(StoreError, match="before entity eviction"):
            await cache.slices.apply(path)
    await cache.slices.apply(path)
    current = await entities(cache)
    assert {name: p.get("description") for name, p in current.items()} == {
        "Pump": "Water", "Valve": None, "Bolt": "Unattributed", "Cap": "Later cap", "First": None, "Second": None}
    assert await cache.long_term.get_related_entities(bob, first.id) == [second]
    assert current["Pump"]["embedding"] == original
    assert cache.embedder.texts[-1] == "Pump: Water"
    assert not await cache.long_term.get_related_entities(bob, shared.id)
    assert "Private" not in str(await dump(cache.store))
    assert not await entries(cache, ["pending"])


async def test_refresh_retires_both_endpoints_after_last_relationship_without_outbox(store, cache, config, tmp_path):
    from test_write_extract import entities

    now = NOW
    source = await server(store, config, clock=lambda: now)
    bob = Scope("bob", "visit", agent_id="desk")
    export = session(source, grants_user_agent("sam", "desk") + (Grant("user:bob", "write"),)).slices.export
    path = tmp_path / "slice"
    await export(path=path, users=["sam", "bob"])
    await cache.slices.apply(path)
    first = await cache.long_term.add_entity(A, "First", "person", description="Private")
    second = await cache.long_term.add_entity(A, "Second", "person")
    await cache.long_term.add_relationship(bob, first.id, second.id, "KNOWS")

    now += timedelta(minutes=1)
    await source.forget(Scope("sam"))
    await export(path=path, users=["sam", "bob"])
    await cache.slices.apply(path)
    assert (await cache.long_term.get_entity(bob, first.id)).description is None
    assert await cache.long_term.get_related_entities(bob, first.id) == [second]

    now += timedelta(minutes=1)
    await source.forget(Scope("bob"))
    await export(path=path, users=["sam", "bob"])
    await cache.slices.apply(path)
    assert not await cache.store.read("MATCH (c:EntityContribution) RETURN c.id", {})
    assert not await entities(cache)


async def test_team_wildcard_keeps_ledger_only_spaces_and_applies_a_demotion(store, cache, config, tmp_path):
    from test_curation_exit import pending_fact, reviewer

    source, proposal, item = await pending_fact(store, config)
    source._clock = lambda: NOW
    member = reviewer(source, team="red")
    await member.review.decide(proposal.id, "promote", level="team", reason="Team timetable")
    path = tmp_path / "slice"
    export = session(source, grants_user_agent("sam", "desk") + (Grant("team:*", "read"),)).slices.export
    await export(path=path, users=["sam"], budget=ZERO)
    await cache.slices.apply(path)
    [promoted] = await cache.lookup(A, item["identifier"])
    assert promoted.space == "team:red"
    source._clock = lambda: NOW + timedelta(minutes=1)
    await member.curation.demote([item["id"]], reason="Timetable changed")
    identifier = keys.new_id()
    await source._write_metadata([forgetting.record_op(
        [dict(identifier=identifier, space="team:blue")], origin=source.origin, reason="legal",
        at=source._now(), by="private-actor", by_kind="human")])
    await export(path=path, users=["sam"], budget=ZERO)
    assert "private-actor" not in path.read_text()
    info = await cache.slices.apply(path)
    assert info.spaces == ("org:", "agent:desk", "team:blue", "team:red", "user:sam")
    assert info.withdrawals == 1 and await forgetting.forgotten(cache, [(identifier, None)])
    with pytest.raises(NotFoundError):
        await cache.lookup(A, item["identifier"])
    assert await cache.store.read(
        "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.space AS space", {}) == [
            {"id": item["identifier"], "rev": promoted.rev, "space": "team:red"}]


async def test_interrupted_refresh_recovers_every_batch(tmp_path, config, monkeypatch):
    """Restart from disk after each committed transaction, including link cleanup."""
    import shutil

    from neo4j_agent_memory import SessionContext, StoreError, _slice_batches as batch
    from neo4j_agent_memory._slice_format import encoded
    from neo4j_agent_memory.slices import record
    from neo4j_agent_memory.stores import RelateStore
    from support.sync_cases import AGENT, GRANTS, RUN, local_cache

    monkeypatch.setattr(batch, "MAX_ROWS", 2)
    monkeypatch.setattr(batch, "MAX_BYTES", 2048)
    base = tmp_path / "base.rl"
    path = tmp_path / "slice"
    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    local = await local_cache(config, base, outbox=True)
    try:
        a = await seed(source)
        b = await source.long_term.add_entity(A, "Venice", "location")
        export = session(source).slices.export
        old = await export(path=path, users=["sam"])
        await local.slices.apply(path)
        decision = await local.reasoning.record_decision(RUN, chosen="visit", entities=[a.id], level="agent")
        await local.long_term.add_relationship(RUN, a.id, b.id, "LOCATED_IN")
        await local.short_term.add_message(A, "user", "Offline")
        pending = await entries(local, ["pending"])
        assert len(pending) == 3
        pins = await pinned(local)
        initial = await dump(local.store)
        source._clock = lambda: NOW + timedelta(minutes=1)
        retired = [keys.new_identifier() for _ in range(3)]
        await source._write_metadata([forgetting.record_op(
            [dict(identifier=i, space="org:") for i in retired],
            at=source._now(), origin=source.origin, reason="legal", by=None, by_kind=None)])
        latest = await export(path=path, users=["sam"], pinned=pins)
        data = path.read_bytes()
    finally:
        await local.close()
        await source.close()

    async def attempt(stop):
        file = tmp_path / f"copy-{stop}.rl"
        shutil.copyfile(base, file)
        path.write_bytes(data)
        cache = await local_cache(config, file, outbox=True)
        commit = cache.store.write_batch
        calls = 0

        async def wrapped(ops):
            nonlocal calls
            assert sum(len(encoded(p)) for _, p in ops) <= batch.MAX_BYTES
            assert sum(len(p["rows"]) if "rows" in p else p.get("limit", 1) for _, p in ops) <= batch.MAX_ROWS
            await commit(ops)
            calls += 1
            if calls == stop:
                raise StoreError("interrupted", committed=True)

        try:
            with monkeypatch.context() as patch:
                patch.setattr(cache.store, "write_batch", wrapped)
                if stop is None:
                    assert await cache.slices.apply(path) == latest
                    assert not path.exists()
                    return calls, await dump(cache.store)
                with pytest.raises(StoreError, match="interrupted"):
                    await cache.slices.apply(path)
        finally:
            await cache.close()

        cache = await local_cache(config, file, outbox=True, clock=lambda: NOW + timedelta(minutes=2))
        try:
            assert path.read_bytes() == data
            assert await entries(cache, ["pending"]) == pending
            current = await record(cache)
            if stop == total:
                # Even a lost reply from the last commit leaves a complete cache.
                assert "applying" not in current and current["sliceId"] == latest.slice_id
            else:
                assert current["applying"] and current["sliceId"] == old.slice_id
                state = await dump(cache.store)
                # Every ledger page precedes eviction. Previously committed
                # tombstones stay durable across the reopen.
                tombstones = [n for n in state["nodes"] if "Tombstone" in n["labels"]]
                assert len(tombstones) == min(2 * stop - 1, len(retired))
                for n in initial["nodes"]:
                    if n["props"].get("syncState") == "local":
                        assert n in state["nodes"]
                assert set(pins) <= set(await pinned(cache))
                for scope in (RUN, Scope("lee", "other", agent_id="desk")):
                    with pytest.raises(LocalStoreError, match="unfinished"):
                        await cache.counts(scope)
                    with pytest.raises(LocalStoreError, match="unfinished"):
                        await cache.long_term.add_fact(scope, "a", "b", "c")
                for grants in (GRANTS, ()):
                    scoped = cache.session(SessionContext("visit", "sam", "desk", cache.origin, AGENT, grants))
                    with pytest.raises(LocalStoreError, match="unfinished"):
                        await scoped.counts()
                    if grants:
                        with pytest.raises(LocalStoreError, match="unfinished"):
                            await scoped.long_term.add_fact("a", "b", "c")
                assert await cache.slices.apply(path) == latest
                assert not path.exists()
            assert await dump(cache.store) == uninterrupted
            assert await forgetting.forgotten(cache, [(i, None) for i in retired]) == {(i, None) for i in retired}
            assert await cache.store.read(
                "MATCH (:Statement {id:$id})-[:ABOUT]->(a:Entity)-[:LOCATED_IN]->(b:Entity) "
                "RETURN a.id AS a,b.id AS b", {"id": decision.id}) == [{"a": a.id, "b": b.id}]
        finally:
            await cache.close()

    total, uninterrupted = await attempt(None)
    assert total > 10
    for stop in range(1, total + 1):
        await attempt(stop)


async def test_push_and_pull_after_interruption(tmp_path, config, monkeypatch):
    from neo4j_agent_memory import StoreError
    from neo4j_agent_memory.slices import record
    from neo4j_agent_memory.stores import RelateStore
    from support.sync_cases import RUN, local_cache

    source = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    cache = await local_cache(config, tmp_path / "local.rl", outbox=True)
    try:
        peer = Loopback(source)
        await cache.slices.pull(peer, users=["sam"])
        await cache.short_term.add_message(RUN, "user", "offline")
        path = tmp_path / "slice"
        source._clock = lambda: NOW + timedelta(minutes=1)
        await session(source).slices.export(path=path, users=["sam"])
        commit = cache.store.write_batch

        async def stop(ops):
            await commit(ops)
            raise StoreError("stopped", committed=True)

        with monkeypatch.context() as patch:
            patch.setattr(cache.store, "write_batch", stop)
            with pytest.raises(StoreError):
                await cache.slices.apply(path)
        assert (await cache.outbox.push(peer)).applied == 1
        source._clock = lambda: NOW + timedelta(minutes=2)
        await cache.slices.pull(peer, users=["sam"])
        assert "applying" not in await record(cache)
        assert (await cache.short_term.get_conversation(RUN)).messages[0].content == "offline"
    finally:
        await cache.close()
        await source.close()
