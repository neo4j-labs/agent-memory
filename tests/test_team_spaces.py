"""A session's write destination is independent of the teams its grants allow it to read."""

from datetime import UTC, datetime

import pytest

from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory.forgetting import tombstones
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_team_writer, grants_user, grants_user_agent, grants_workspace,
)
from support.recording import RecordingStore, dump
from test_levels_read import Embedder


def session(memory, grants, team="other"):
    return memory.session(SessionContext("work", "u", "a", memory.origin, Principal("editor", "human"), grants, team))


@pytest.fixture
async def memory(store, config):
    memory = Memory(RecordingStore(store), Embedder(), config.with_values({"agents.enabled": True}),
                    clock=lambda: datetime(2026, 8, 11, tzinfo=UTC))
    await memory.setup()
    return memory


async def test_multiple_teams_and_vector_ties(memory):
    m = memory
    items = {}
    for team in ("north", "south", "other"):
        writer = session(m, grants_team_writer(team), team)
        items[team] = await writer.long_term.add_preference(
            "routing", "Choose rail", level="team", statement_id="preference-" + team)
    two = (Grant("team:south", "read"), Grant("team:north", "read"))
    reader = session(m, two)
    m.store.calls.clear()
    result = await reader.search("rail", kinds=("preference",))
    assert [h.id for h in result.hits] == ["preference-north", "preference-south"]
    assert all(set(h.legs) == {"vector", "fulltext"} for h in result.hits)
    reads = [q for op, q, _ in m.store.calls if op == "read"]
    assert sum(q.count(" IN (VECTOR INDEX ") for q in reads) == 2
    assert (await reader.lookup(items["north"].identifier))[0].item.id == items["north"].id
    with pytest.raises(NotFoundError):
        await reader.lookup(items["other"].identifier)
    for grants, expected in (
        (grants_user("u"), []), (grants_user_agent("u", "a"), []), (grants_agent_wide("a"), []),
        (grants_user("u", "north"), ["north"]), (grants_user_agent("u", "a", "north"), ["north"]),
        (grants_agent_wide("a", "north"), ["north"]), (grants_org_read(), []),
        (grants_workspace(), ["north", "other", "south"]),
    ):
        hits = await session(m, grants).long_term.search_preferences("rail")
        assert [h.id for h in hits.hits] == [items[t].id for t in expected]
    before = await dump(m.store.inner)
    with pytest.raises(VisibilityError):
        await reader.long_term.add_preference("routing", "Choose rail", level="team")
    with pytest.raises(ValueError, match="team_id"):
        await reader.long_term.add_fact("Desk", "uses", "rail", level="team", team_id="north")
    assert await dump(m.store.inner) == before


async def test_explicit_team_forget_and_tombstone(memory):
    m = memory
    writer = session(m, grants_team_writer("north"), "north")
    item = await writer.long_term.add_fact("Desk", "uses", "rail", level="team")
    before = await dump(m.store.inner)
    for grants in (grants_user("u", "north"), grants_user_agent("u", "a", "north"),
                   grants_agent_wide("a", "north"), grants_team_writer("north")):
        with pytest.raises(VisibilityError):
            await session(m, grants).forget_memory(item.identifier, reason="error")
    assert before == await dump(m.store.inner)
    await session(m, grants_workspace()).forget_memory(item.identifier, reason="error")
    assert [t.identifier async for t in tombstones(m, spaces=["team:north"])] == [item.identifier]
    assert not [t async for t in tombstones(m, spaces=["team:other"])]


async def test_team_erasure_trims_only_unsupported_content(memory):
    m = memory
    for user in ("u", "v"):
        await m.remember(Scope(user, "case-" + user), [{"role": "user", "content": "ticket", "id": "msg-" + user}])
    writer = session(m, grants_team_writer("north"), "north")
    shared = await writer.long_term.add_fact("Transit", "uses", "rail", level="team")
    single = await writer.long_term.add_fact("Transit", "uses", "road", level="team")
    # A future promotion can attach support from more than one user.
    await m.store.write(
        "MATCH (u:Message {id:'msg-u'}), (v:Message {id:'msg-v'}), (a:Statement {id:$shared}), (b:Statement {id:$single}) "
        "CREATE (a)-[:EXTRACTED_FROM]->(v), (a)-[:EXTRACTED_FROM]->(u), (b)-[:EXTRACTED_FROM]->(u)",
        {"shared": shared.id, "single": single.id})
    await m.forget(Scope("u"))
    assert await m.store.read(
        "MATCH (s:Statement {space:'team:north'})-[:EXTRACTED_FROM]->(m:Message) "
        "RETURN s.id AS id, s.boundUserId AS bound, m.id AS support", {}) == [
            dict(id=shared.id, bound=None, support="msg-v")]
    assert [t.identifier async for t in tombstones(m, spaces=["team:north"])] == [single.identifier]


@pytest.mark.parametrize("separate", [False, True])
async def test_competing_decision_ids_cannot_move_between_teams(memory, monkeypatch, separate):
    import asyncio

    from neo4j_agent_memory import ScopeError

    # Two independent clients can observe a free id before either commits.
    # Within one Memory all callers share its statement lock.
    other = memory
    if separate:
        other = Memory(memory.store, Embedder(), memory.config)
        await other.setup()
        barrier = asyncio.Barrier(2)
        for client in (memory, other):
            read = client.reasoning._recorded_decision

            async def overlap(*args, read=read):
                result = await read(*args)
                if result is None:
                    await barrier.wait()
                return result

            monkeypatch.setattr(client.reasoning, "_recorded_decision", overlap)

    writers = {key: session(m, grants_team_writer(key), key) for key, m in (("north", memory), ("south", other))}
    results = await asyncio.gather(*(
        view.reasoning.record_decision(decision_id="route", chosen=team, level="team")
        for team, view in writers.items()
    ), return_exceptions=True)
    assert sum(isinstance(r, ScopeError) for r in results) == 1, results
    for (team, view), result in zip(writers.items(), results):
        if isinstance(result, ScopeError):
            with pytest.raises(NotFoundError):
                await view.reasoning.set_decision_outcome("route", "failed")
        else:
            assert result.chosen == team and result.conversation_id is None
            changed = await view.reasoning.set_decision_outcome("route", "confirmed")
            assert changed.identifier == result.identifier and changed.chosen == team
            repeated = await view.reasoning.record_decision(decision_id="route", chosen=team, level="team")
            assert repeated.identifier == result.identifier
            assert (await view.lookup(result.identifier))[0].item.chosen == team
    assert not await memory.store.read("MATCH (c:Conversation) RETURN c.id AS id", {})


async def test_team_only_statement_writes_leave_personal_runs_alone(memory):
    view = session(memory, grants_team_writer("north"), "north")
    for item in (await view.long_term.add_fact("rail", "beats", "road", level="team"),
                 await view.long_term.add_preference("routing", "rail", level="team")):
        assert item.conversation_id is None
    with pytest.raises(VisibilityError):
        await view.reasoning.record_decision(chosen="rail", level="team", based_on=["personal"])
    with pytest.raises(VisibilityError):
        await view.reasoning.record_decision(chosen="rail", level="team", entities=["org"])
    assert not await memory.store.read("MATCH (c:Conversation) RETURN c.id AS id", {})
