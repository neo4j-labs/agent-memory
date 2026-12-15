"""Hold one caller's grants and try another caller's reads, writes and tool calls."""

from dataclasses import replace

import pytest

from neo4j_agent_memory import ConfigError, Grant, Memory, NotFoundError, Scope, VisibilityError
from neo4j_agent_memory.keys import new_identifier
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_team_writer, grants_user, grants_user_agent, grants_workspace,
)
from neo4j_agent_memory.tools import call_tool
from support.recording import RecordingStore, dump, unchanged
from test_w1_isolation import W, bind, seed

UA = Scope("U", "ua", agent_id="A")
VB = Scope("V", "vb", agent_id="B")
GRANTS = grants_user_agent("U", "A")


async def seeded(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    refs, _, _ = await seed(memory)
    return memory, refs


async def refused(store, error, call):
    async with unchanged(store):
        with pytest.raises(error) as caught:
            await call
    return str(caught.value)


async def test_foreign_ids_are_not_write_targets(store, config):
    # Existing personal entities keep their owners when the workbench is enabled.
    old = Memory(store, config=config)
    await old.setup()
    one = await old.long_term.add_entity(Scope("V"), "tokPrivateOne", "Place")
    two = await old.long_term.add_entity(Scope("V"), "tokPrivateTwo", "Place")
    await old.long_term.add_relationship(Scope("V"), one.id, two.id, "NEAR")
    m, refs = await seeded(store, config)
    trace = await m.reasoning.start_trace(VB, "tokTraceVB")
    step = await m.reasoning.add_step(VB, trace.id, thought="tokThoughtVB")
    decision = await m.reasoning.record_decision(VB, chosen="tokChoiceVB")
    assert (await m.reasoning.get_trace_with_steps(VB, trace.id)).steps[0].id == step.id
    assert (await m.long_term.get_entity_by_name(VB, one.name)).id == one.id
    assert await m.long_term.get_related_entities(VB, one.id)
    assert (await m.lookup(VB, decision.identifier))[0].item.id == decision.id
    ctx = bind(m, UA, GRANTS)
    for target, args in ((m, (UA,)), (m.session(ctx), ())):
        reasoning, entities = target.reasoning, target.long_term
        await refused(store, NotFoundError, reasoning.add_step(*args, trace.id, action="read"))
        await refused(store, NotFoundError, reasoning.record_tool_call(*args, step.id, "read", {}))
        await refused(store, NotFoundError, reasoning.complete_trace(*args, trace.id, success=True))
        await refused(store, NotFoundError, reasoning.set_decision_outcome(*args, decision.id, "done"))
        msg, fact = refs["tokMessageVB"], refs["tokPersonalV"]
        async with unchanged(store):
            assert await target.short_term.delete_message(*args, msg.id) is False
        async with unchanged(store):
            assert await target.retention.reinstate(*args, [msg.id, fact.id]) == 0
        await refused(store, NotFoundError, entities.get_entity(*args, one.id))
        async with unchanged(store):
            assert await entities.get_entity_by_name(*args, one.name) is None
        async with unchanged(store):
            assert not await entities.get_related_entities(*args, one.id)
        async with unchanged(store):
            assert await reasoning.get_trace_with_steps(*args, trace.id) is None
        await refused(store, NotFoundError, entities.add_relationship(*args, one.id, two.id, "NEAR"))
        # A session must have workspace share permission before the merge even looks up an id.
        await refused(store, NotFoundError if args else VisibilityError,
                      entities.merge_duplicate_entities(*args, one.id, two.id))
        for identifier in (fact.identifier, refs["tokBoundVB"].identifier, new_identifier()):
            for call in (target.lookup(*args, identifier), target.forget_memory(*args, identifier, reason="error")):
                assert await refused(store, NotFoundError, call) == f"no memory {identifier!r}"

    for tool in ("memory_add_step", "memory_complete_trace"):
        async with unchanged(store):
            result = await call_tool(m, ctx, tool, {"trace_id": trace.id})
            assert result["error"].startswith("NotFoundError")
    tokens = {"tokMessageVB", "tokPersonalV", "tokBoundVB", "tokPrivateOne", "tokPrivateTwo",
              "tokMessageUA", "tokWorkspace"}
    result = await call_tool(m, ctx, "memory_search", {"query": " ".join(sorted(tokens)), "limit": 20})
    assert {t for t in tokens if t in str(result["results"])} == {"tokMessageUA", "tokWorkspace"}


async def test_wildcards_are_grants_only(store, config):
    recording = RecordingStore(store)
    m, _ = await seeded(recording, config)
    ctx = bind(m, UA, GRANTS)
    recording.calls.clear()
    for factory in (
        lambda: m.session(replace(ctx, user_id="*", grants=(Grant("user:*", "write"),))),
        lambda: Scope("*"), lambda: Scope("U", agent_id="*"), lambda: Scope("U", team_id="*"),
        lambda: m.session(replace(ctx, agent_id="a*b")),
    ):
        async with unchanged(store):
            with pytest.raises(ValueError, match=r"cannot contain '\*'"):
                factory()
    await refused(store, ValueError, m.agents.create(W, "*", name="forged"))
    assert recording.calls == []


async def test_literal_user_ids_never_alias_another_space(store, config):
    m, refs = await seeded(store, config)
    users = ["a:b", "user:V", "V ", "旅人"]
    tokens = {user: f"tokOdd{i}" for i, user in enumerate(users)}
    for user, text in tokens.items():
        scope = Scope(user, text)
        await m.session(bind(m, scope, grants_user(user))).short_term.add_message("user", text)
    rows = await store.read("MATCH (m:Message) RETURN m.space AS space, m.content AS text", {})
    assert {r["text"]: r["space"] for r in rows if r["text"] in tokens.values()} == {
        text: "user:" + user for user, text in tokens.items()}
    query = " ".join([*tokens.values(), "tokPersonalV", "tokMessageVB"])
    for user, text in tokens.items():
        scope = Scope(user, text)
        for reader, args in ((m, (Scope(user),)), (m.session(bind(m, scope, grants_user(user))), ())):
            hits = (await reader.search(query, *args, kinds=("message", "fact"))).hits
            assert [h.item.content for h in hits] == [text]
            await refused(store, NotFoundError, reader.lookup(*args, refs["tokPersonalV"].identifier))


async def test_team_address_does_not_supply_grants(store, config):
    m, refs = await seeded(store, config)
    ctx = bind(m, Scope("Z", team_id="T2"), grants_user("Z", "T"))
    reader = m.session(ctx)
    query = "tokTeamOne tokTeamTwo"
    assert not (await m.search(query, Scope("Z", team_id="T9"), kinds=["fact"])).hits
    assert [h.id for h in (await reader.search(query, kinds=["fact"])).hits] == [refs["tokTeamOne"].id]
    assert [h.id for h in (await m.search(query, Scope("Z", team_id="T2"), kinds=["fact"])).hits] == [
        refs["tokTeamTwo"].id]
    other = refs["tokTeamTwo"].identifier
    await refused(store, NotFoundError, reader.lookup(other))
    await refused(store, NotFoundError, reader.forget_memory(other, reason="error"))
    shared = Scope("", team_id="T")
    writer = m.session(bind(m, shared, grants_team_writer("T")))
    for caller, args in ((reader, ()), (m, (shared,)), (writer, ())):
        await refused(store, VisibilityError, caller.long_term.add_fact(*args, "team", "is", "new", level="team"))


async def test_agent_targets_cannot_override_grants(store, config):
    m, _ = await seeded(store, config)
    for scope, grants in ((UA, GRANTS), (Scope.agent("A"), grants_agent_wide("A"))):
        view = m.session(bind(m, scope, grants))
        for call in (
            view.runs.list(agent_id="B"), view.runs.stats(agent_id="B"), view.runs.similar("tokMessageVB", agent_id="B"),
            view.run_sets.create(name="other", agent_id="B", conversation_ids=["vb"]),
            view.skills.distill(agent_id="B"), view.agents.update("B", name="forged"),
            view.runs.assign(["vb"], agent_id="A"),
        ):
            await refused(store, VisibilityError, call)


async def test_agents_off_honors_only_the_bound_user(store, config):
    m = Memory(store, config=config)
    await m.setup()
    user = m.session(bind(m, UA, grants_user("U")))
    msg = await user.short_term.add_message("user", "tokUser")
    assert await store.read("MATCH (m:Message) RETURN m.space AS space", {}) == [{"space": "user:U"}]
    assert (await user.search("tokUser")).hits[0].id == msg.id
    await refused(store, ConfigError, user.long_term.add_fact("a", "is", "b", level="agent"))
    for grants in ((Grant("user:V", "write"),), grants_workspace(), grants_org_read()):
        other = m.session(bind(m, UA, grants))
        await refused(store, VisibilityError, other.short_term.add_message("user", "forged"))
        await refused(store, VisibilityError, other.search("tokUser"))
        await refused(store, ConfigError, other.counts())
        await refused(store, ConfigError, other.wipe())
        await refused(store, VisibilityError, other.forget())


async def test_forget_removes_only_the_affected_run_contribution(store, config):
    m, _ = await seeded(store, config)
    for scope, grants, description in ((VB, grants_user_agent("V", "B"), "tokRetained"),
                                       (UA, GRANTS, "tokForgotten")):
        actor = m.session(bind(m, scope, grants))
        await actor.long_term.add_entity("tokCommon", "Place", description=description)
    before = str(await dump(store))
    assert "tokRetained" in before and "tokForgotten" in before
    await m.forget(Scope("U"))
    entity = await m.long_term.get_entity_by_name(VB, "tokCommon")
    assert entity.description == "tokRetained"
    assert "tokForgotten" not in str(await dump(store))
