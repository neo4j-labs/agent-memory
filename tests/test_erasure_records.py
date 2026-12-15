"""Public deletion records and same-store recovery. Run against both engine fixtures."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError
from neo4j_agent_memory import forgetting, revisions, spaces
from neo4j_agent_memory.snapshot import snapshot_graph, restore_graph
from neo4j_agent_memory.stores import RelateStore


async def test_revision_forget_and_receive(store, config):
    mem = Memory(store, config=config)
    await mem.setup()
    scope = Scope("a")
    old = await mem.reasoning.record_decision(scope, chosen="tea", decision_id="drink")
    new = await mem.reasoning.set_decision_outcome(scope, old.id, "coffee")
    identifier = old.identifier
    with pytest.raises(ValueError):
        await mem.forget_memory(scope, identifier, rev="unknown", reason="legal")
    await mem.forget_memory(scope, identifier, rev=old.rev, reason="legal")
    with pytest.raises(NotFoundError):
        await mem.lookup(scope, identifier, rev=old.rev)
    assert (await mem.lookup(scope, identifier))[0].rev == new.rev
    await mem.forget_memory(scope, identifier, rev=new.rev, reason="legal")
    with pytest.raises(NotFoundError):
        await mem.lookup(scope, identifier)
    assert await revisions.revise(mem, "decision", identifier, {"rev": new.rev}) == "forgotten"
    assert await revisions.revise(mem, "decision", identifier, {"rev": "again", "parentRevs": [new.rev],
                                                                "chosen": "water", "text": "Drink water"}) == "applied"
    assert (await mem.lookup(scope, identifier))[0].rev == "again"
    await mem.forget_memory(scope, identifier, reason="user_request")
    assert await revisions.revise(mem, "decision", identifier, {"rev": "never"}) == "forgotten"


@pytest.mark.parametrize("use_file", [False, True])
async def test_restore_honours_forget_and_withdrawal(store, config, tmp_path, use_file):
    memory = Memory(store, config=config)
    await memory.setup()
    alice, bob = Scope("a", "ca"), Scope("b", "cb")
    await memory.remember(alice, [{"role": "user", "content": "Secret mountain"}])
    e = await memory.long_term.add_entity(alice, "Secret island", "place")
    f = await memory.long_term.add_fact(bob, "tea", "is", "green")
    g = await memory.long_term.add_fact(bob, "sky", "is", "blue")
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.forget_memory(bob, f.identifier, reason="legal", by="operator")
    await memory.forget_memory(bob, f.identifier, reason="legal")
    await forgetting.write_withdrawal(memory, identifier=g.identifier, rev=g.rev, space="user:b")
    await memory.forget(Scope("a"))
    assert (await forgetting.erasures(memory, ["a"]))["a"]
    deleted = [r async for r in forgetting.tombstones(memory, spaces=["user:a", "user:b"])]
    assert {t.identifier for t in deleted} == {e.identifier, f.identifier}
    assert all(not hasattr(t, "space") for t in deleted)
    with pytest.raises(ScopeError, match="erased"):
        await memory.short_term.add_message(alice, "user", "past", created_at=datetime(2001, 1, 1, tzinfo=timezone.utc))
    await memory.short_term.add_message(alice, "user", "new")
    ledger = store
    if use_file:
        ledger = tmp_path / "after.jsonl"
        await snapshot_graph(store, ledger)
    dest = await RelateStore.open(tmp_path / "target.rl")
    try:
        restored = Memory(dest, config=config)
        await restored.setup()
        info = await restore_graph(dest, before, forgotten=ledger)
        assert info.skipped >= 5
        await restored.setup()
        assert restored.origin == memory.origin
        assert await dest.read("MATCH (n) WHERE n:Message OR n:Statement OR n:Entity RETURN n.id AS id", {}) == []
        assert len(await forgetting.forgotten(restored, [(e.identifier, None), (f.identifier, "other")])) == 2
    finally:
        await dest.close()


@pytest.mark.parametrize("batch_nodes", [1, None])
async def test_shared_erasure_rejects_backdated_writes(store, config, batch_nodes):
    memory = Memory(store, config=config.with_values({"forget.batch_nodes": batch_nodes}))
    await memory.setup()
    await memory.forget(Scope(""))
    assert (await forgetting.erasures(memory, [""]))[""]
    shared = Scope("", "shared-chat")
    past = datetime(2001, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ScopeError, match="erased"):
        await memory.short_term.add_message(shared, "user", "past", created_at=past)
    with pytest.raises(ScopeError, match="erased"):
        await memory.reasoning.start_trace(shared, "past", started_at=past)
    assert await memory.short_term.add_message(shared, "user", "new")
    assert await memory.reasoning.start_trace(shared, "new")


async def test_team_forget_and_wipe_permissions(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True, "forget.batch_nodes": 2}))
    await m.setup()
    scope = Scope("u", team_id="t")
    fact = await m.long_term.add_fact(scope, "sky", "is", "blue", level="team")

    def session(grants):
        return m.session(SessionContext("s", "u", "", m.origin, Principal("member", "human"), grants))

    member = session(spaces.grants_workspace())
    with pytest.raises(VisibilityError):
        await session(spaces.grants_user("u", "t")).forget_memory(fact.identifier, reason="error")
    with pytest.raises(ValueError):
        await m.forget(scope)
    with pytest.raises(VisibilityError):
        await m.forget(Scope(""))
    with pytest.raises(VisibilityError):
        await member.wipe()
    assert (await member.counts()).by_label["Fact"] == 1
    await member.forget_memory(fact.identifier, reason="error")
    await m.long_term.add_fact(Scope("a"), "milk", "is", "white")
    assert await session(spaces.grants_workspace_admin()).wipe() == 1
    assert (await member.counts()).by_label == {"Tombstone": 1}
    assert await m.wipe(Scope.workspace(), keep_workbench=False) == 0
    assert await forgetting.forgotten(m, [(fact.identifier, None)]) == {(fact.identifier, None)}


async def test_restore_cannot_reinstate_a_forgotten_contribution(store, config, tmp_path):
    from datetime import timedelta
    from test_entity_contributions import versions

    now = datetime(2026, 5, 1, tzinfo=timezone.utc)
    memory = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: now)
    await memory.setup()
    a, b = Scope("u", agent_id="a"), Scope("v", agent_id="b")
    await memory.long_term.add_entity(a, "Porto", "City", description="retained")
    now += timedelta(days=1)
    entity = await memory.long_term.add_entity(b, "Porto", "City", description="forgotten text")
    first, second = await versions(store)
    assert first["chosen"] == "forgotten text"
    source = tmp_path / "old.jsonl"
    await snapshot_graph(store, source)
    await memory.forget_memory(b, entity.identifier, rev=second["version"], reason="legal")
    dest = await RelateStore.open(tmp_path / "recover.rl")
    try:
        await Memory(dest, config=config).setup()
        info = await restore_graph(dest, source, forgotten=store)
        assert info.skipped == 2
        only, = await versions(dest)
        assert only["description"] == only["chosen"] == "retained"
        assert only["version"] == first["version"]
        assert "forgotten text" not in str(await dest.read("MATCH (n) RETURN properties(n)", {}))
    finally:
        await dest.close()


@pytest.mark.parametrize("revision", ["version", "publication"])
async def test_old_snapshot_cannot_republish_erased_skill_content(store, config, tmp_path, revision):
    from support.skill_scenarios import finish, run, setup

    memory = await setup(store, config)
    workspace = Scope.workspace()
    for name in ("first", "second"):
        await run(memory, name)
    sid = await finish(memory, workspace, await memory.skills.distill(Scope.agent("a")))
    await memory.skills.publish(workspace, sid, audience="workspace")
    version, = await store.read(
        "MATCH (s:Skill {id:$id})-[:HAS_VERSION]->(v:SkillVersion) "
        "RETURN s.identifier AS identifier, v.rev AS version, s.rev AS publication", {"id": sid})
    before = tmp_path / "skill.jsonl"
    await snapshot_graph(store, before)
    await memory.forget_memory(workspace, version["identifier"], rev=version[revision], reason="legal")
    await memory.wipe(workspace, keep_workbench=False)
    await restore_graph(store, before)
    assert await memory.skills.list(workspace) == []
    assert not await store.read("MATCH (p) WHERE p:SkillStep OR p:SkillComponent RETURN p.id AS id", {})
    assert not await store.read(
        "MATCH (s:Skill)-[:HAS_VERSION]->(v:SkillVersion) WHERE v.emptied IS NULL OR "
        "v.skillMd IS NOT NULL OR s.name IS NOT NULL OR s.description IS NOT NULL RETURN s.id AS id", {})


@pytest.mark.parametrize("enabled", [False, True])
async def test_repeat_forget_respects_the_original_space(store, config, enabled):
    m = Memory(store, config=config.with_values({"agents.enabled": enabled}))
    await m.setup()

    def session(user, grants):
        return m.session(SessionContext("s", user, "", m.origin, Principal("editor", "human"), grants))

    fact = await m.long_term.add_fact(Scope("u"), "toast", "is", "warm")
    owner = session("u", spaces.grants_user("u"))
    other = session("v", spaces.grants_user("v"))
    member = session("u", spaces.grants_workspace())
    for erased in (False, True):
        for caller in (other, member):
            with pytest.raises(NotFoundError, match="no memory"):
                await caller.forget_memory(fact.identifier, reason="legal")
        with pytest.raises(NotFoundError, match="no memory"):
            await m.forget_memory(Scope("v"), fact.identifier, reason="legal")
        await owner.forget_memory(fact.identifier, reason="error" if erased else "legal")
    records = [t async for t in forgetting.tombstones(m, spaces=["user:u"])]
    assert [(t.identifier, t.reason) for t in records] == [(fact.identifier, "legal")]
