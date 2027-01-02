"""Principal-bound views never accept an identity or a scope from the caller."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError,
)
from neo4j_agent_memory.session import MemorySession
from neo4j_agent_memory.spaces import grants_user, grants_user_agent

USER = Principal("alice", "human")
CONTEXT = SessionContext("weekend", "alice", "traveller", "store:trip", USER, team_id="guides")
CHAT = Scope("alice", "weekend")
MESSAGE = {"role": "user", "content": "Ride the train to Bristol."}


@pytest.mark.parametrize("create", [
    lambda: Principal(None, "human"),
    lambda: Principal("id", 1),
    lambda: Grant(None, "read"),
    lambda: Grant("user:alice", 0),
    lambda: Grant("user:alice", "read", 1),
    *(lambda key=key: replace(CONTEXT, **{key: 1}) for key in
      ("session_id", "user_id", "agent_id", "origin", "principal", "grants", "consent", "team_id")),
    lambda: replace(CONTEXT, grants=(None,)),
    lambda: replace(CONTEXT, grants=""),
])
def test_wrong_field_types(create):
    with pytest.raises(TypeError):
        create()


@pytest.mark.parametrize("create", [
    lambda: Principal("", "human"),
    lambda: Principal("id", "person"),
    lambda: Grant("", "read"),
    lambda: Grant("user:alice", "admin"),
    lambda: Grant("user:alice", "read", ""),
    lambda: replace(CONTEXT, session_id=""),
    lambda: replace(CONTEXT, origin=""),
    lambda: replace(CONTEXT, team_id=""),
    lambda: replace(CONTEXT, consent="unknown"),
    lambda: replace(CONTEXT, principal=Principal("another", "agent")),
])
def test_invalid_field_values(create):
    with pytest.raises(ValueError):
        create()


def test_an_immutable_context_copies_grants_and_deduplicates_in_order():
    grants = [Grant("user:alice", "read"), Grant("org:", "read"), Grant("user:alice", "read")]
    ctx = replace(CONTEXT, grants=grants, principal=Principal("traveller", "agent"), consent="terms")
    grants.clear()
    assert ctx.grants == (Grant("user:alice", "read"), Grant("org:", "read"))
    assert ctx.consent == "terms" and ctx.team_id == "guides"
    assert {ctx: True}[replace(ctx)]
    with pytest.raises(AttributeError):
        ctx.agent_id = "another"
    shared = SessionContext("import", "", "", "store:trip", Principal("job", "system"))
    assert shared.team_id is None and shared.grants == ()


def _context(memory, user="alice", conversation="weekend"):
    return replace(CONTEXT, origin=memory.origin, user_id=user, session_id=conversation, grants=grants_user(user))


def _scoped_methods(memory):
    # Discover namespaces from the memory, independently of the view's allowlist.
    targets = {"": memory}
    for key in dir(memory):
        if key.startswith("_"):
            continue
        try:
            value = getattr(memory, key)
        except ConfigError:
            continue
        if type(value).__module__.startswith("neo4j_agent_memory.namespaces"):
            targets[key] = value
    for namespace, obj in targets.items():
        for name, _ in inspect.getmembers(type(obj), inspect.isfunction):
            method = getattr(obj, name)
            if not name.startswith("_") and "scope" in inspect.signature(method).parameters:
                yield namespace, name, method


@pytest.mark.parametrize(("enabled", "curation"), ((False, False), (True, False), (True, True)))
async def test_every_scoped_call_has_a_session_form_and_nothing_can_override_the_binding(
    store, config, monkeypatch, enabled, curation,
):
    memory = Memory(store, config=config.with_values({
        "agents.enabled": enabled, "curation.enabled": curation,
    }))
    with pytest.raises(TypeError, match="SessionContext"):
        memory.session(CHAT)
    await memory.setup()
    for name in ("read", "write", "write_batch"):
        monkeypatch.setattr(store, name, AsyncMock(side_effect=AssertionError(f"unexpected {name}")))
    session = memory.session(_context(memory))
    assert isinstance(session, MemorySession)
    assert not any(hasattr(session, name) for name in ("store", "setup", "close", "session"))
    seen = set()
    for namespace, name, method in _scoped_methods(memory):
        seen.add(namespace)
        bound = getattr(getattr(session, namespace, session), name)
        sig = inspect.signature(method)
        assert inspect.signature(bound) == sig.replace(
            parameters=[p for p in sig.parameters.values() if p.name not in {"scope", "session_id", "by"}]
        )
        for key in ("scope", "user_id", "agent_id", "space", "by", "team_id", "session_id"):
            if key == "agent_id" and "agent_id" in sig.parameters:
                # A workbench caller can select a target agent, never the caller.
                continue
            with pytest.raises(ValueError, match=key):
                await bound(**{key: "other"})
        with pytest.raises(ValueError, match="Scope"):
            await bound(Scope("other"))
    assert {"", "short_term", "long_term", "reasoning", "retention"} <= seen
    if enabled:
        assert {"agents", "runs", "review", "skills", "ontologies"} <= seen
    assert ("curation" in seen) == curation
    with pytest.raises(ValueError, match="Scope"):
        await session.remember([{**MESSAGE, "metadata": {"data": [Scope("other")]}}])
    with pytest.raises(ValueError, match="Scope"):
        await session.search("train", Scope("other"))


async def _org_entity(memory, scope):
    return await memory.long_term.add_entity(Scope("alice"), "Bristol", "City")


async def _released_agent_fact(memory, scope):
    item = await memory.long_term.add_fact(scope, "Desk", "opens at", "eight", level="agent")
    released = await memory.review.release(Scope.workspace(), [item.id])
    assert released.released == (item.id,)
    return item


async def _team_fact(memory, scope):
    return await memory.long_term.add_fact(scope, "Desk", "opens at", "eight", level="team")


@pytest.mark.parametrize(("scope", "grants", "space", "create"), [
    (Scope("alice"), grants_user("alice"), "org:", _org_entity),
    (Scope(""), grants_user("alice"), "org:", _org_entity),
    (Scope("alice", agent_id="travel"), grants_user_agent("alice", "travel"), "agent:travel", _released_agent_fact),
    (Scope("alice", team_id="guides"), grants_user("alice", team="guides"), "team:guides", _team_fact),
])
async def test_forget_memory_checks_grants_only_through_a_session(store, config, scope, grants, space, create):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    session = memory.session(replace(_context(memory), grants=grants, agent_id=scope.agent_id or "",
                                     team_id=scope.team_id))
    item = await create(memory, scope)

    [visible] = await session.lookup(item.identifier)
    assert visible.space == space
    with pytest.raises(VisibilityError) as denied:
        await session.forget_memory(item.identifier, reason="error")
    assert (denied.value.permission, denied.value.space) == ("forget", space)
    assert await memory.lookup(scope, item.identifier) == [visible]
    await memory.forget_memory(scope, item.identifier, reason="error")
    with pytest.raises(NotFoundError):
        await memory.lookup(scope, item.identifier)


async def test_session_merge_stays_in_its_user_partition(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    ctx = _context(memory)
    alice = memory.session(ctx).long_term
    source = await alice.add_entity("Bristol", "City")
    target = await alice.add_entity("Bristol UK", "City")
    bob = memory.session(_context(memory, user="bob")).long_term
    other = await bob.add_entity("Bristol", "City")
    reader = memory.session(replace(ctx, grants=(Grant("user:alice", "read"),)))
    with pytest.raises(VisibilityError, match="write.*user"):
        await reader.long_term.merge_duplicate_entities(source.id, target.id)
    await alice.merge_duplicate_entities(source.id, target.id)
    assert (await alice.get_entity(source.id)).merged_into == target.id
    assert (await bob.get_entity(other.id)).merged_into is None


async def test_session_learns_only_for_its_user_across_conversations(store):
    from support.recording import dump
    from test_learn import BOOKING, make, record, skills

    memory = await make(store)
    for user, cid in (("alice", "older"), ("alice", "weekend"), ("bob", "private")):
        await record(memory, user, cid, "Change booking", BOOKING)
    ctx = _context(memory)
    before = await dump(store)
    for grants in ((), (Grant("user:alice", "read"),), (Grant("user:bob", "write"),)):
        with pytest.raises(VisibilityError, match="write"):
            await memory.session(replace(ctx, grants=grants)).learn()
    assert await dump(store) == before
    assert not memory.llm.calls
    result = await memory.session(replace(ctx, grants=(Grant("user:alice", "write"),))).learn()
    assert result.stage("learn").model_calls == 1
    assert [r["userId"] for r in await skills(memory)] == ["alice"]
    assert await store.read("MATCH (:SkillVersion)-[:DISTILLED_FROM]->(t:ReasoningTrace) "
                            "RETURN t.conversationId AS cid ORDER BY cid", {}) == [{"cid": "older"}, {"cid": "weekend"}]
    assert (await memory.learn(Scope("alice"))).stage("learn").written == {"unchanged": 1}


async def test_session_learn_directs_agent_callers_to_jobs(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    for grants in ((), grants_user("alice")):
        with pytest.raises(ConfigError, match="skills.distill"):
            await memory.session(replace(_context(memory), grants=grants)).learn()


async def test_delegation_and_conversation_ownership(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    session = memory.session(_context(memory))
    [message] = await session.remember([MESSAGE])
    conversation = await session.short_term.get_conversation()
    assert conversation == await memory.short_term.get_conversation(CHAT)
    assert (conversation.id, conversation.session_id, conversation.user_id) == ("weekend", "weekend", "alice")
    assert [m.id for m in conversation.messages] == [message.id]
    assert await session.search("train", kinds=["message"]) == await memory.search("train", CHAT, kinds=["message"])
    assert await session.context("train", 256) == await memory.context("train", CHAT, 256)
    assert await session.recall_procedures("train") == await memory.recall_procedures("train", CHAT)
    assert await session.recall_traces("train") == await memory.recall_traces("train", CHAT)
    assert await session.flush() == await memory.flush(CHAT)
    assert await session.learn() == await memory.learn(Scope("alice"))
    trace = await session.reasoning.start_trace("buy a ticket")
    step = await session.reasoning.add_step(trace.id, action="request")
    await session.reasoning.record_tool_call(step.id, "prices", {"route": "Bristol"})
    await session.reasoning.complete_trace(trace.id, success=True)
    assert await session.reasoning.get_trace_with_steps(trace.id) == await memory.reasoning.get_trace_with_steps(CHAT, trace.id)
    assert await session.retention.archived() == await memory.retention.archived(CHAT)
    foreign = memory.session(_context(memory, user="bob"))
    assert await foreign.short_term.get_conversation() is None
    with pytest.raises(ScopeError):
        await foreign.remember([MESSAGE])
    assert await session.short_term.get_conversation() is not None


@pytest.mark.parametrize("first", ("message", "trace", "statement"))
async def test_new_conversations_use_the_session_id(first, store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    session = memory.session(_context(memory))
    if first == "message":
        await session.short_term.add_message("user", "hello")
    elif first == "trace":
        await session.reasoning.start_trace("trip")
    else:
        await session.long_term.add_fact("Alice", "visits", "Bristol")
    assert (await session.short_term.get_conversation()).session_id == CONTEXT.session_id


async def test_sessions_do_not_share_state_or_forget_the_whole_user(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    sessions = [memory.session(_context(memory, conversation=c)) for c in ("today", "tomorrow")]
    await asyncio.gather(*(session.remember([MESSAGE]) for session in sessions))
    await sessions[0].forget()
    assert await sessions[0].short_term.get_conversation() is None
    assert (await sessions[1].short_term.get_conversation()).id == "tomorrow"


def test_literal_session_ids():
    for identity in ({"user_id": "*"}, {"agent_id": "a*"}, {"team_id": "*t"}):
        with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
            replace(CONTEXT, grants=(Grant("user:*", "write"),), **identity)
    with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
        Principal("a*b", "agent")
    ctx = replace(CONTEXT, session_id="*", user_id="user:V", agent_id="a:b", team_id="旅 行")
    assert (ctx.session_id, ctx.user_id, ctx.agent_id, ctx.team_id) == ("*", "user:V", "a:b", "旅 行")
