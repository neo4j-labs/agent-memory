"""The ready-made grant sets and the trusted scope table describe the same reads."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from neo4j_agent_memory import (
    AgentsConfig, ConfigError, Grant, Memory, Principal, Scope, ScopeError, SessionContext, VisibilityError,
    queries as Q,
)
from neo4j_agent_memory.spaces import (
    ReadableSpace, check, grant_admin, grants_agent_wide, grants_org_read, grants_team_writer,
    grants_user, grants_user_agent, grants_workspace, grants_workspace_admin, readable,
)

A = grants_user_agent("u", "a")
B = grants_user("u")
C = grants_agent_wide("a")
D = grants_workspace()
E = grants_org_read()
ADMIN = grants_workspace_admin()
WRITER = grants_team_writer("t")


def context(origin, grants, *, user="u", agent="a", team=None):
    return SessionContext("chat", user, agent, origin, Principal("member", "human"), grants, team)


@pytest.fixture
async def memory(store, config):
    memory = Memory(store, config=replace(config, agents=AgentsConfig(enabled=True)))
    await memory.setup()
    return memory


@pytest.mark.parametrize("key", [
    "*", "org", "org:x", "org:*", ":x", "memory:x", "user:", "team:", "user:u*",
    "team:*x", "agent:**", "user:*:x", "user", "AGENT:a",
])
def test_invalid_space(key):
    with pytest.raises(ValueError):
        context("store", (Grant(key, "read"),))


@pytest.mark.parametrize(("key", "permission", "part"), [
    ("user:u", "read", "all"), ("user:*", "write", "runs"), ("user:u", "forget", "numbers"),
    ("user:*", "share", "runs"), ("team:t", "read", "numbers"), ("agent:a", "read", "runs"),
    ("org:", "read", "runs"),
])
def test_only_user_reads_accept_parts(key, permission, part):
    with pytest.raises(ValueError):
        context("store", (Grant(key, permission, part),))


def test_identifiers_cannot_turn_an_exact_grant_into_a_pattern():
    for factory in (grants_user, grants_agent_wide, grants_team_writer):
        for identifier in ("*", "a*b"):
            with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
                factory(identifier)
    for identifier in ("", "*"):
        with pytest.raises(ValueError):
            grants_user("u", team=identifier)
    with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
        Grant("agent:a*b", "read")
    ctx = context("store", grants_user("app:customer"))
    check(ctx, "read", "user:app:customer")
    with pytest.raises(VisibilityError):
        check(ctx, "read", "user:app")


async def test_origin_is_checked_at_binding(memory):
    with pytest.raises(ScopeError, match="origin"):
        memory.session(context("a-different-store", B))
    memory.session(context(memory.origin, ()))


async def test_named_sessions_match_the_scope_table(memory):
    for scope, grants in (
        (Scope("u", agent_id="a"), A), (Scope("u"), B), (Scope.agent("a"), C),
        (Scope.workspace(), D), (Scope(""), E), (Scope.agent(""), grants_agent_wide("")),
        (Scope("u", agent_id="a", team_id="t"), grants_user_agent("u", "a", team="t")),
        (Scope("u", team_id="t"), grants_user("u", team="t")),
    ):
        assert readable(memory.session(context(memory.origin, grants))) == readable(scope)
    assert readable(Scope.agent(""))[0] == ReadableSpace("agent:", None)
    assert readable(Scope("u", agent_id="a")) == (
        ReadableSpace("user:u", None), ReadableSpace("agent:a", None, ("u",)), ReadableSpace("org:", None),
    )
    assert readable(Scope.agent("a")) == (
        ReadableSpace("agent:a", None), ReadableSpace("user:*", "numbers"), ReadableSpace("org:", None),
    )
    assert readable(Scope.workspace()) == (
        ReadableSpace("user:*", "runs"), ReadableSpace("agent:*", None, ("*",)),
        ReadableSpace("org:", None), ReadableSpace("team:*", None),
    )


async def test_parts_bindings_and_overlapping_grants(memory):
    def spaces(*grants):
        return readable(memory.session(context(memory.origin, grants)))

    assert spaces(Grant("user:u", "forget"), Grant("user:u", "share")) == ()
    assert spaces(Grant("agent:a", "write"), Grant("user:u", "read", "numbers")) == (
        ReadableSpace("agent:a", None), ReadableSpace("user:u", "numbers"),
    )
    assert spaces(Grant("user:*", "read", "numbers"), Grant("user:u", "read", "runs"),
                  Grant("user:v", "write"), Grant("agent:a", "write")) == (
        ReadableSpace("user:*", "numbers"), ReadableSpace("user:u", "runs"),
        ReadableSpace("user:v", None), ReadableSpace("agent:a", None, ("u", "v")),
    )
    assert spaces(Grant("user:*", "read", "runs"), Grant("user:u", "read", "numbers"),
                  Grant("user:v", "write"), Grant("user:v", "read", "runs"),
                  Grant("agent:a", "read"), Grant("agent:*", "read")) == (
        ReadableSpace("user:*", "runs"), ReadableSpace("user:v", None),
        ReadableSpace("agent:*", None, ("*",)),
    )
    # Only the two workbench sets hold the wide read needed for a draft skill's text.
    for grants in (A, B, C, D, E, ADMIN, WRITER, grant_admin()):
        assert any(s.bound_to == ("*",) for s in spaces(*grants)) == (grants in (D, ADMIN))


@pytest.mark.parametrize(("grants", "permissions"), [
    (A, ("read", "write")), (B, ()), (C, ("read",)), (D, ("read", "forget", "share")),
    (ADMIN, ("read", "forget", "share")), (E, ()), (grant_admin(), ()), (WRITER, ()),
])
def test_no_space_creator_or_implied_forget(grants, permissions):
    ctx = context("store", grants)
    for permission in ("read", "write", "forget", "share"):
        if permission in permissions:
            check(ctx, permission, "agent:a")
        else:
            with pytest.raises(VisibilityError, match=rf"{permission}.*agent"):
                check(ctx, permission, "agent:a")


@pytest.mark.parametrize(("permission", "space", "allowed", "refused"), [
    # Conversations, per-item forget, and agent retirement.
    ("forget", "user:u", (A, B), (C, D, E, ADMIN)),
    ("forget", "user:v", (), (A, B, C, D, ADMIN)),
    ("forget", "agent:a", (D, ADMIN), (A, B, C)),
    ("forget", "agent:", (D, ADMIN), (A, B, C)),
    # Runs, verdicts, run sets, analysis and distillation.
    ("write", "user:u", (A, B), (C, D, ADMIN)),
    ("share", "user:u", (D, ADMIN), (A, B, C)),
    ("read", "agent:a", (C, D), (B, E)),
    ("read", "agent:b", (D, ADMIN), (A, C)),
    ("read", "agent:*", (D, ADMIN), (A, B, C)),
    # Publication, review, curation, workspace management/counts and wipe.
    ("share", "agent:a", (D, ADMIN), (A, C)),
    ("share", "org:", (D, ADMIN), (A, B, C, E, grant_admin())),
    ("write", "org:", (ADMIN, grant_admin()), (A, B, C, D, E)),
    ("forget", "org:", (ADMIN,), (A, B, C, D, E, grant_admin())),
    # Team reads, direct writes, forget/removal, promotion and demotion.
    ("read", "team:t", (D, ADMIN, WRITER, grants_user("u", team="t"), grants_agent_wide("a", team="t")),
     (A, B, C, E, grant_admin(), grants_user("u", team="other"))),
    ("write", "team:t", (WRITER,), (A, B, C, D, ADMIN, grants_user_agent("u", "a", team="t"))),
    ("share", "team:t", (D, ADMIN), (A, B, C, WRITER)),
    ("forget", "team:t", (D, ADMIN), (A, B, C, WRITER)),
])
def test_operation_permissions(permission, space, allowed, refused):
    for grants in allowed:
        check(context("store", grants), permission, space)
    for grants in refused:
        with pytest.raises(VisibilityError, match=rf"{permission}.*{space.partition(':')[0]}") as error:
            check(context("store", grants), permission, space)
        assert (error.value.permission, error.value.space) == (permission, space)


async def test_grant_details_distinguish_public_and_derived_targets(memory):
    session = memory.session(context(memory.origin, ()))
    with pytest.raises(VisibilityError, match="^read permission required on agent space$") as error:
        await session.agents.get("desk:west")
    assert (error.value.permission, error.value.space) == ("read", "agent:desk:west")
    with pytest.raises(VisibilityError) as error:
        await session.search("question")
    assert error.value.permission is error.value.space is None

    item = await memory.long_term.add_fact(Scope("v", team_id="west:desk"), "x", "is", "y", level="team")
    wildcard = Grant("team:*", "read")
    for target, grants, expected in (
        (None, (wildcard,), "team"),
        ("west:desk", (wildcard,), "team:west:desk"),
        (None, (wildcard, Grant("team:west:desk", "share")), "team:west:desk"),
    ):
        session = memory.session(context(memory.origin, grants, team=target))
        with pytest.raises(VisibilityError, match="^forget permission required on team space$") as error:
            await session.forget_memory(item.identifier, reason="error")
        assert vars(error.value) == {"permission": "forget", "space": expected}


def _reject_access(memory, monkeypatch):
    async def status_only(query, params):
        assert query == Q.RETIRED_AGENTS and params == {"agentIds": ["a"]}
        return []

    monkeypatch.setattr(memory.store, "read", status_only)
    for name in ("write", "write_batch"):
        monkeypatch.setattr(memory.store, name, AsyncMock(side_effect=AssertionError(f"unexpected {name}")))


async def test_missing_grants_are_checked_before_access(memory, monkeypatch):
    session = memory.session(context(memory.origin, (), user="customer-id"))
    _reject_access(memory, monkeypatch)
    with pytest.raises(ConfigError, match="skills.distill"):
        await session.learn()
    for call in (
        session.remember([]), session.short_term.add_message("user", "x"), session.short_term.add_messages([]),
        session.reasoning.start_trace("x"), session.reasoning.add_step("x"), session.reasoning.complete_trace("x"),
        session.reasoning.record_tool_call("step", "tool", {}), session.reasoning.record_decision(chosen="x"),
        session.reasoning.set_decision_outcome("x", None), session.retention.reinstate(["x"]),
        session.retention.release(["x"]), session.retention.clear(), session.flush(),
        session.long_term.add_entity("x", "y"), session.long_term.add_relationship("x", "y", "z"),
        session.long_term.add_fact("x", "y", "z"),
        session.long_term.add_preference("x", "y"),
    ):
        with pytest.raises(VisibilityError, match="write.*user") as exc:
            await call
        assert "customer-id" not in str(exc.value)
    with pytest.raises(VisibilityError, match="share.*org"):
        await session.long_term.merge_duplicate_entities("x", "y")
    share_only = memory.session(context(memory.origin, (Grant("org:", "share"),)))
    with pytest.raises(VisibilityError, match="read.*org"):
        await share_only.long_term.merge_duplicate_entities("x", "y")
    for call in (session.search("x"), session.context("x"), session.short_term.get_conversation(),
                 session.recall_traces("x"), session.recall_procedures("x"), session.retention.archived()):
        with pytest.raises(VisibilityError, match="read"):
            await call


async def test_forget_and_read_are_independent(memory, monkeypatch):
    _reject_access(memory, monkeypatch)
    for grants, missing in (
        ((Grant("user:u", "write"),), "forget"),
        ((Grant("user:u", "forget"),), "read"),
        ((Grant("user:u", "forget"), Grant("user:*", "read", "numbers")), "read"),
        (D, "forget"), (ADMIN, "forget"),
    ):
        session = memory.session(context(memory.origin, grants))
        for call in (session.forget(), session.short_term.delete_message("m"), session.short_term.clear_session()):
            with pytest.raises(VisibilityError, match=rf"{missing}.*user"):
                await call


async def test_session_targets_require_their_own_permissions(memory, monkeypatch):
    session = memory.session(context(memory.origin, grants_user("u", team="other"), team="t"))
    assert ReadableSpace("team:other", None) in readable(session)
    assert ReadableSpace("team:t", None) not in readable(session)
    _reject_access(memory, monkeypatch)
    for level in ("agent", "team"):
        with pytest.raises(VisibilityError, match=rf"write.*{level}"):
            await session.long_term.add_fact("x", "y", "z", level=level)
        with pytest.raises(VisibilityError, match=rf"write.*{level}"):
            await session.reasoning.record_decision(chosen="x", level=level)
    with pytest.raises(VisibilityError, match="write.*team"):
        await session.long_term.add_preference("x", "y", level="team")


async def test_agents_off_checks_only_the_bound_partition(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    user = memory.session(context(memory.origin, A, team="t"))
    assert readable(user) == readable(Scope("u"), enabled=False) == (ReadableSpace("user:u", None),)
    assert user._scope.agent_id is None and user._scope.team_id is None
    shared = memory.session(replace(context(memory.origin, E, user=""), session_id="other"))
    assert readable(shared) == readable(Scope(""), enabled=False) == (ReadableSpace("org:", None),)
    with pytest.raises(VisibilityError, match="write.*org"):
        await shared.remember([])
    with pytest.raises(VisibilityError, match="read"):
        await memory.session(context(memory.origin, E)).search("x")
    await user.remember([{"role": "user", "content": "Trip to Bristol"}])
    runs = memory.session(context(memory.origin, D))
    assert (await runs.short_term.get_conversation()).messages
    assert (await runs.search("Bristol", kinds=["message"])).hits
    with pytest.raises(VisibilityError):
        await runs.context("x")
    with pytest.raises(VisibilityError):
        await runs.search("x", kinds=["message", "fact"])
    with pytest.raises(VisibilityError):
        await memory.session(context(memory.origin, C)).short_term.get_conversation()
    await user.forget()
    assert await user.short_term.get_conversation() is None


async def test_agent_and_team_writes_use_the_session_destinations(memory):
    writer = memory.session(context(memory.origin, A + WRITER, team="t"))
    await writer.long_term.add_fact("Trip", "uses", "rail", level="agent", statement_id="agent-fact")
    await writer.long_term.add_preference("travel", "rail", level="team", statement_id="team-pref")
    await writer.reasoning.record_decision(chosen="train", level="team", decision_id="team-decision")
    updated = await writer.reasoning.set_decision_outcome("team-decision", "booked")
    assert updated.outcome == "booked"
    reader = memory.session(context(memory.origin, grants_user("u", team="t"), team="t"))
    with pytest.raises(VisibilityError, match="write.*team"):
        await reader.reasoning.set_decision_outcome("team-decision", "forged")
    rows = await memory.store.read("MATCH (s:Statement) RETURN s.id AS id, s.space AS space, s.outcome AS outcome", {})
    assert {r["id"]: (r["space"], r["outcome"]) for r in rows} == {
        "agent-fact": ("agent:a", None), "team-pref": ("team:t", None), "team-decision": ("team:t", "booked"),
    }
