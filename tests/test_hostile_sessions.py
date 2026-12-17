"""Check the grant boundary separately from trusted program scope visibility."""

from dataclasses import replace

import pytest

from neo4j_agent_memory import Counts, Grant, Memory, NotFoundError, Scope, ScopeError, VisibilityError
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_user, grants_user_agent, grants_workspace, grants_workspace_admin,
)
from support.recording import unchanged
from test_hostile_isolation import GRANTS, UA, VB, refused, seeded
from test_w1_isolation import A, ORG, TEAM, UA as BOUND, W, bind, identifier_answers
from test_w1_permissions import expected_tombstones


async def test_no_session_overrides(store, config):
    m, _ = await seeded(store, config)
    ctx = bind(m, UA, GRANTS)
    async with unchanged(store):
        with pytest.raises(ScopeError, match="origin"):
            m.session(replace(ctx, origin="another-store"))
    session = m.session(ctx)
    for key in ("user_id", "agent_id", "team_id", "space", "by", "scope"):
        await refused(store, ValueError, session.long_term.add_fact("a", "is", "b", **{key: "V"}))
    batch = [{"role": "user", "content": "test", "metadata": {"scope": VB}}]
    await refused(store, ValueError, session.short_term.add_messages(batch))
    await refused(store, VisibilityError, session.long_term.add_fact("a", "is", "b", level="workspace"))
    user = m.session(bind(m, Scope("U"), grants_user("U")))
    await refused(store, ScopeError, user.long_term.add_fact("a", "is", "b", level="agent"))


async def test_workspace_permissions_do_not_follow_from_read_or_forget(store, config):
    m, _ = await seeded(store, config)
    for grants in (grants_workspace(), grants_workspace_admin()):
        assert isinstance(await m.session(bind(m, W, grants)).counts(), Counts)
    for grants in (grants_agent_wide("A"), grants_user("U"), (Grant("org:", "read"), Grant("org:", "forget"))):
        await refused(store, VisibilityError, m.session(bind(m, W, grants)).counts())
    await refused(store, VisibilityError, m.session(bind(m, W, grants_workspace())).wipe())
    for scope in (Scope("U"), Scope.agent("A"), Scope("")):
        await refused(store, VisibilityError, m.counts(scope))
        await refused(store, VisibilityError, m.wipe(scope))


async def test_foreign_conversation_stays_with_its_owner(store, config):
    m, refs = await seeded(store, config)
    session = m.session(bind(m, Scope("U", "vb"), grants_user("U")))
    await refused(store, ScopeError, session.short_term.add_message("user", "forged"))
    async with unchanged(store):
        assert await session.short_term.get_conversation() is None
    async with unchanged(store):
        await session.forget()
    async with unchanged(store):
        assert (await session.flush()).complete
    assert (await m.short_term.get_conversation(VB)).messages[0].id == refs["tokMessageVB"].id


async def test_foreign_run_matches_absent(store, config):
    m, _ = await seeded(store, config)
    runs = await m.run_sets.create(W, name="tokOtherSet", agent_id="B", conversation_ids=["vb"])
    assert (await m.run_sets.get(W, runs.id)).name == "tokOtherSet"

    async def answers(target):
        args = (Scope("U", "vb", agent_id="A"),) if target is m else ()
        kw = {} if args else {"conversation_id": "vb"}
        return await identifier_answers(store, (
            ("get", target.runs.get(*args, **kw)),
            ("list", target.verdicts.list(*args, **kw)),
            ("state", target.verdicts.state(*args, **kw)),
            ("record", target.verdicts.record(*args, value="success", **kw)),
            ("judge", target.verdicts.request_judge(*args, **kw)),
            ("run_set", target.run_sets.get(*args, runs.id)),
            ("agent", target.agents.get(*args, "B")),
        ))

    user = m.session(bind(m, UA, GRANTS))
    wide = m.session(bind(m, Scope.agent("A"), grants_agent_wide("A")))
    targets = (m, user, wide)
    # Use the same ids in both calls. A denied grant names the agent the caller supplied.
    hidden = [await answers(target) for target in targets]
    await m.wipe(W, keep_workbench=False)
    assert hidden == [await answers(target) for target in targets]
    assert hidden[0]["agent"] == (
        VisibilityError, "read permission required on agent records", {"permission": None, "space": None})
    for session in hidden[1:]:
        assert session["agent"] == (
            VisibilityError, "read permission required on agent space", {"permission": "read", "space": "agent:B"})


async def check_removed(store, item, space, call):
    async with expected_tombstones(store, item.identifier, space, "error"):
        await call
    assert not await store.read("MATCH (n {id:$id}) RETURN n.id AS id", {"id": item.id})


async def test_readable_is_insufficient_for_session_forget(store, config):
    m, refs = await seeded(store, config)
    ua = m.session(bind(m, UA, GRANTS))
    team = m.session(bind(m, UA, grants_user_agent("U", "A", "T"), "T"))
    for token in ("tokWorkspace", "tokFreeA", "tokTeamOne", "tokPersonalV"):
        item = refs[token]
        if token == "tokPersonalV":
            await refused(store, NotFoundError, ua.forget_memory(item.identifier, reason="error"))
            continue
        # UA alone cannot even read T. A read grant changes the refusal, not the outcome.
        if token == "tokTeamOne":
            await refused(store, NotFoundError, ua.forget_memory(item.identifier, reason="error"))
        reader = team if token == "tokTeamOne" else ua
        assert (await reader.lookup(item.identifier))[0].item.id == item.id
        await refused(store, VisibilityError, reader.forget_memory(item.identifier, reason="error"))
    personal = refs["tokPersonalU"]
    await check_removed(store, personal, "user:U", ua.forget_memory(personal.identifier, reason="error"))


PERSONAL = {"tokPersonalU"}


@pytest.mark.parametrize(("scope", "expected"), [
    (Scope("U"), PERSONAL | ORG),
    (Scope("U", agent_id="A"), PERSONAL | ORG | A | BOUND),
    (Scope("U", team_id="T"), PERSONAL | ORG | TEAM),
    (Scope(""), ORG),
], ids=["user", "agent", "team", "shared"])
async def test_program_forget_follows_lookup(store, config, scope, expected):
    m, refs = await seeded(store, config)
    if scope.agent_id or scope.team_id:
        await refused(store, ValueError, m.forget(scope))
    memories = {token: item for token, item in refs.items() if getattr(item, "identifier", None)}
    readable = {}
    for token, item in memories.items():
        async with unchanged(store):
            try:
                [head] = await m.lookup(scope, item.identifier)
            except NotFoundError:
                continue
            assert head.item.id == item.id
            readable[token] = head.space
    assert readable.keys() == expected
    for token, item in memories.items():
        call = m.forget_memory(scope, item.identifier, reason="error")
        if token in readable:
            await check_removed(store, item, readable[token], call)
        else:
            await refused(store, NotFoundError, call)


async def test_learn_is_bound_to_the_user_across_runs(store, config):
    m = Memory(store, config=config)
    await m.setup()
    session = m.session(bind(m, Scope("U"), grants_user("U")))
    assert await session.learn() == await m.learn(Scope("U"))
