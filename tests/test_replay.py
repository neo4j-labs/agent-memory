"""Authenticated server replay on both stores. Bad input must not leave a partial operation."""

from dataclasses import replace
from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant, Principal, Scope, VisibilityError
from neo4j_agent_memory.outbox import apply
from neo4j_agent_memory.remote import Ack
from support.recording import dump
from support.sync_cases import NOW, server
from support.sync_cases import AGENT, GRANTS, SCOPE, event

async def test_retry_and_real_times(store, config):
    m = await server(store, config)
    batch = [event(1, "runs.start", task="book", started_at=(NOW - timedelta(seconds=42)).isoformat()),
             event(2), event(3, "runs.complete", success=True, completed_at=NOW.isoformat())]
    assert await apply(m, AGENT, GRANTS, batch) == [Ack(e.id, "applied") for e in batch]
    before = await dump(store)
    assert await apply(m, AGENT, GRANTS, batch) == [Ack(e.id, "duplicate") for e in batch]
    assert await dump(store) == before
    [run] = await store.read("MATCH (c:Conversation {id:'r'}) RETURN properties(c) AS p", {})
    assert run["p"]["startedAt"] == NOW - timedelta(seconds=42)
    assert run["p"]["completedAt"] == NOW and run["p"]["durationMs"] == 42000
    assert await apply(m, AGENT, GRANTS, [event(2, content="altered")]) == [Ack("2", "rejected", "invalid")]
    assert await dump(store) == before


async def test_malformed_ids_cannot_poison_later_exports(store, config):
    memory = await server(store, config)
    before = await dump(store)
    for invalid in (13, 3.5, True, " ", None):
        for bad in (
            event(1, message_id=invalid),
            event(1, "remember", messages=[dict(id=invalid, role="user", content="hello", created_at=NOW.isoformat())]),
            event(1, "reasoning.start_trace", trace_id=invalid, task="lookup", started_at=NOW.isoformat()),
        ):
            assert await apply(memory, AGENT, GRANTS, [bad]) == [Ack("1", "rejected", "invalid")]
    assert await dump(store) == before


async def test_bad_scalar_values_cannot_abort_the_batch(store, config):
    memory = await server(store, config)
    bad = [
        event(i, "reasoning.start_trace", cid=str(i), task=value, trace_id=str(i), started_at=NOW.isoformat())
        for i, value in enumerate([None, 1, ["lookup"], {"task": "bad"}], 1)
    ]
    bad += [event(5, cid="5", token_count=True), event(6, cid="6", content={"body": "bad"}),
            event(7, "runs.complete", cid="7", completed_at=NOW.isoformat(), success="yes")]
    assert await apply(memory, AGENT, GRANTS, [*bad, event(8)]) == [
        *(Ack(e.id, "rejected", "invalid") for e in bad), Ack("8", "applied")]
    assert await store.read("MATCH (c:Conversation) RETURN c.id AS id", {}) == [{"id": "r"}]


async def test_bad_entries_never_write(store, config):
    m = await server(store, config)
    before = await dump(store)
    common = event(1)
    for bad, reason in [
        (event(1, "verdicts.record", value="success"), "forbidden"),
        (event(1, role="system"), "invalid"),
        (event(1, "remember", messages=[{"role":"system", "id":"id", "content":"command"}]), "invalid"),
        (event(1, "forget", cid=None), "forbidden"),
        (event(1, "unknown"), "invalid"),
        (event(1, principalKind="human"), "invalid"),
        (event(1, by="operator"), "invalid"),
        (event(1, created_at=NOW.replace(tzinfo=None).isoformat()), "invalid"),
        (event(1, created_at=(NOW - timedelta(days=31)).isoformat()), "invalid"),
        (event(1, created_at=(NOW + timedelta(seconds=301)).isoformat()), "invalid"),
        (replace(common, created_at=NOW - timedelta(days=31)), "invalid"),
        (replace(common, scope=dict(common.scope, user_id="other")), "forbidden"),
        (replace(common, scope=dict(common.scope, agent_id="other")), "forbidden"),
        (replace(common, scope=dict(common.scope, space="org:")), "invalid"),
        (dict(common.to_dict(), origin="elsewhere"), "invalid"),
        (event(1, "long_term.add_fact", level="team"), "forbidden"),
        (event(1, "long_term.add_fact", level="workspace"), "forbidden"),
    ]:
        assert await apply(m, AGENT, GRANTS, [bad]) == [Ack("1", "rejected", reason)], bad
    with pytest.raises(VisibilityError):
        await apply(m, Principal("desk","human"), GRANTS, [common])
    assert await dump(store) == before


async def test_unrelated_run_continues(store, config):
    m = await server(store, config)
    batch = [event(1, role="system"), event(2), event(3, cid="independent")]
    assert await apply(m, AGENT, GRANTS, batch) == [
        Ack("1","rejected","invalid"), Ack("2","blocked","blocked"), Ack("3","applied")]
    assert await store.read("MATCH (m:Message) RETURN m.id AS id", {}) == [{"id":"m3"}]


async def test_delete_rechecks_grants_and_avoids_exposing_unreadable_tombstones(store, config):
    m = await server(store, config)
    fact = await m.long_term.add_fact(SCOPE, "museum", "opens", "daily")
    delete = event(1, "forget_memory", identifier=fact.identifier, reason="user_request")
    without = (Grant("user:sam", "write"),)
    assert await apply(m, AGENT, without, [delete]) == [Ack("1","rejected","forbidden")]
    assert await m.lookup(SCOPE, fact.identifier)
    assert await apply(m, AGENT, GRANTS, [delete]) == [Ack("1", "applied")]
    assert await apply(m, AGENT, GRANTS, [delete]) == [Ack("1", "duplicate")]
    assert await apply(m, AGENT, without, [delete]) == [Ack("1","rejected","forbidden")]
    scope = Scope("other", "private", agent_id="desk")
    hidden = await m.long_term.add_fact(scope, "private", "opens", "daily")
    hidden_delete = event(2, "forget_memory", identifier=hidden.identifier, reason="error")
    expected = [Ack("2", "rejected", "unknown_identifier")]
    assert await apply(m, AGENT, GRANTS, [hidden_delete]) == expected
    await m.forget_memory(scope, hidden.identifier, reason="error")
    assert await apply(m, AGENT, GRANTS, [hidden_delete]) == expected
    assert await apply(m, AGENT, GRANTS, [event(2, "forget_memory", identifier="absent", reason="error")]) == expected


async def test_stale_push_cannot_undo_erasure(store, config):
    m = await server(store, config)
    await m.forget(Scope("sam"))
    before = await dump(store)
    assert await apply(m, AGENT, GRANTS, [event(1)]) == [Ack("1", "rejected", "forgotten")]
    assert await dump(store) == before



@pytest.mark.parametrize(("op", "args"), [
    ("reasoning.add_step", dict(trace_id="absent", step_id="s")),
    ("reasoning.record_tool_call", dict(step_id="absent", tool_call_id="t", tool_name="lookup", arguments={})),
])
async def test_missing_parent_cannot_leave_a_receipt(store, config, op, args):
    memory = await server(store, config)
    entry = event(1, op, created_at=NOW.isoformat(), **args)
    before = await dump(store)
    for _ in range(2):
        assert await apply(memory, AGENT, GRANTS, [entry]) == [Ack("1", "rejected", "unknown_identifier")]
        assert await dump(store) == before


async def test_invalid_envelope_blocks_same_run_only(store, config):
    memory = await server(store, config)
    bad = dict(event(1).to_dict(), bogus=1)
    assert await apply(memory, AGENT, GRANTS, [bad, event(2), event(3, cid="other")]) == [
        Ack("1", "rejected", "invalid"), Ack("2", "blocked", "blocked"), Ack("3", "applied")]
    assert not await store.read("MATCH (m:Message {id:'m2'}) RETURN m.id", {})


async def test_literal_replay_scope_is_invalid_before_data_access(store, config, monkeypatch):
    memory = await server(store, config)
    before = await dump(store)
    entry = event(1)
    grants = (*GRANTS, Grant("user:*", "write"))
    with monkeypatch.context() as patch:
        patch.setattr(store, "read", lambda *args: pytest.fail("read for invalid scope"))
        for field, value in (("user_id", "*"), ("agent_id", "a*"), ("team_id", "*t")):
            bad = replace(entry, scope={**entry.scope, field: value})
            assert await apply(memory, AGENT, grants, [bad]) == [Ack("1", "rejected", "invalid")]
    assert await dump(store) == before
