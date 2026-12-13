"""Space placement and ownership for explicit calls, through program scopes and sessions."""

import pytest

from neo4j_agent_memory import (
    ConfigError, Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError,
)
from neo4j_agent_memory.spaces import grants_team_writer, grants_user_agent
from support.recording import dump

OWNER = Scope("u", conversation_id="c", workspace_id="w", agent_id="a", team_id="t")


async def node(store, label, key):
    (row,) = await store.read(f"MATCH (n:{label} {{id: $key}}) RETURN properties(n) AS data", {"key": key})
    return row["data"]


async def enabled(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    return memory


@pytest.mark.parametrize("via_session", [False, True])
async def test_each_explicit_write(store, config, via_session):
    memory = await enabled(store, config)
    if via_session:
        context = SessionContext("c", "u", "a", memory.origin, Principal("a", "agent"),
                                 grants=(*grants_user_agent("u", "a", team="t"), *grants_team_writer("t")), team_id="t")
        target, args = memory.session(context), ()
    else:
        target, args = memory, (OWNER,)
    (message,) = await target.remember(*args, [{"role": "user", "content": "Write a note"}])
    trace = await target.reasoning.start_trace(*args, "a task")
    step = await target.reasoning.add_step(*args, trace.id, thought="plan")
    call = await target.reasoning.record_tool_call(*args, step.id, "calculator", {})
    await target.reasoning.complete_trace(*args, trace.id, success=True)
    for label, key in (("Conversation", "c"), ("Message", message.id), ("ReasoningTrace", trace.id),
                       ("AgentStep", step.id), ("ToolCall", call.id)):
        stored = await node(store, label, key)
        assert stored["space"] == "user:u" and stored["agentId"] == "a"
    long = target.long_term
    a = await long.add_entity(*args, "Ada", "Person")
    b = await long.add_entity(*args, "Anne", "Person")
    relation = await long.add_relationship(*args, a.id, b.id, "KNOWS")
    entity = await node(store, "Entity", a.id)
    assert entity["key"] == "w:|person|ada" and entity["space"] == "org:"
    assert entity.get("userId") is None and entity["createdByAgent"] == "a"
    assert await store.read("MATCH ()-[r {id: $id}]->() RETURN r.space AS space, r.createdByAgent AS agent",
                            {"id": relation.id}) == [{"space": "org:", "agent": "a"}]
    for level, space in ((None, "user:u"), ("agent", "agent:a"), ("team", "team:t")):
        fact = await long.add_fact(*args, "A", "likes", "B", level=level, statement_id=space)
        assert fact == await long.add_fact(*args, "A", "likes", "B", level=level, statement_id=space)
        decision = await target.reasoning.record_decision(*args, chosen="go", level=level)
        changed = await target.reasoning.set_decision_outcome(*args, decision.id, "arrived")
        assert changed.outcome == "arrived"
        items = [fact, decision]
        if level != "agent":
            items.append(await long.add_preference(*args, "travel", "cycling", level=level))
        for item in items:
            stored = await node(store, "Statement", item.id)
            assert stored["space"] == space
            assert stored.get("userId") == ("u" if not level else None)
            assert stored.get("agentId") == ("a" if level == "agent" else None)
            assert stored.get("boundUserId") == ("u" if level == "agent" else None)
            assert stored.get("teamId") == ("t" if level == "team" else None)


async def test_refusals_do_not_change_the_graph(store, config):
    memory = await enabled(store, config)
    await memory.long_term.add_fact(OWNER, "I", "like", "X", statement_id="bound", level="agent")
    decision = await memory.reasoning.record_decision(OWNER, chosen="go", decision_id="d", level="agent")
    trace = await memory.reasoning.start_trace(OWNER, "book")
    before = await dump(store)
    for scope, level, error in (
        (OWNER, "user:u", ValueError), (OWNER, "workspace", VisibilityError),
        (Scope(""), None, VisibilityError), (Scope.agent("a"), "agent", VisibilityError),
        (Scope.workspace(), None, VisibilityError), (Scope("u"), "agent", ScopeError), (Scope("u"), "team", ScopeError),
    ):
        with pytest.raises(error):
            await memory.long_term.add_fact(scope, "A", "likes", "B", level=level)
    with pytest.raises(ValueError):
        await memory.long_term.add_preference(OWNER, "travel", "walking", level="agent")
    with pytest.raises(ScopeError):
        await memory.short_term.add_message(Scope("u", "c", agent_id="b"), "user", "pass")
    with pytest.raises(ScopeError):
        await memory.reasoning.add_step(Scope("u", agent_id="b"), trace.id)
    other = Scope("v", agent_id="a")
    with pytest.raises(ScopeError):
        await memory.long_term.add_fact(other, "I", "like", "X", statement_id="bound", level="agent")
    with pytest.raises(NotFoundError):
        await memory.reasoning.set_decision_outcome(other, decision.id, "overwrite")
    assert await dump(store) == before
    message = await memory.short_term.add_message(Scope("u", "c"), "user", "join")
    assert (await node(store, "Message", message.id))["agentId"] == "a"


async def test_agents_off_and_enabling_later(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    original = await dump(store)
    for scope, level in ((OWNER, None), (Scope("u", team_id="t"), None), (Scope.agent(""), None),
                         (Scope.workspace(), None), (Scope("u"), "personal"), (Scope("u"), "team")):
        with pytest.raises(ConfigError):
            await memory.long_term.add_fact(scope, "A", "likes", "B", level=level)
    assert await dump(store) == original
    for user, expected in (("", "org:"), ("u", "user:u")):
        scope = Scope(user, "c" + user)
        trace = await memory.reasoning.start_trace(scope, "lookup")
        step = await memory.reasoning.add_step(scope, trace.id)
        call = await memory.reasoning.record_tool_call(scope, step.id, "search", {})
        fact = await memory.long_term.add_fact(scope, "A", "likes", "B")
        for label, key in (("ReasoningTrace", trace.id), ("AgentStep", step.id), ("ToolCall", call.id),
                           ("Statement", fact.id)):
            row = await node(store, label, key)
            assert row["space"] == expected and "agentId" not in row
    old = await memory.long_term.add_entity(Scope("u"), "Ada", "Person")
    memory = await enabled(store, config)
    new = await memory.long_term.add_entity(Scope("u", workspace_id="one"), "Ada", "Person")
    same = await memory.long_term.add_entity(Scope("v", workspace_id="two"), "Ada", "Person")
    assert old.id != new.id == same.id
    assert (await node(store, "Entity", old.id))["key"] == "u|person|ada"
    assert (await node(store, "Entity", old.id))["space"] == "user:u"
    assert (await node(store, "Entity", new.id))["space"] == "org:"
