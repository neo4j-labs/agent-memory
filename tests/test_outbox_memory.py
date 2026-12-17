"""Local delivery exercises the same graph writes and permissions as an authenticated session."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant, LocalStoreError, NotFoundError, Scope
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.remote import Ack
from support.recording import dump
from support.sync_cases import RUN, pair
from support.sync_cases import NOW


async def test_pending_lists_only_queued_operations_in_sequence_without_changing_the_journal(pair):
    local, _, remote = pair
    await local.slices.pull(remote, users=["sam"])
    assert await local.outbox.pending() == []
    await local.short_term.add_message(RUN, "user", "delivered")
    assert (await local.outbox.push(remote)).applied == 1
    assert await local.outbox.pending() == []

    remote.grants = ()
    await local.short_term.add_message(RUN, "user", "rejected")
    await local.short_term.add_message(RUN, "assistant", "blocked")
    report = await local.outbox.push(remote)
    assert (report.rejected, report.blocked) == (1, 1)

    another = Scope("sam", "another", agent_id="desk")
    await local.short_term.add_message(another, "user", "first")
    await local.short_term.add_message(another, "assistant", "second")
    before = await dump(local.store)
    pending = await local.outbox.pending()
    assert [(entry.state, entry.args["content"]) for entry in pending] == [
        ("pending", "first"), ("pending", "second")]
    assert pending[0].seq < pending[1].seq
    assert await local.outbox.rejected() == list(report.failures)
    assert await dump(local.store) == before


async def test_expired_cache_refuses_pending_but_can_still_deliver(pair, monkeypatch):
    local, _, remote = pair
    info = await local.slices.pull(remote, users=["sam"])
    await local.short_term.add_message(RUN, "user", "private")
    monkeypatch.setattr(local, "_clock", lambda: info.expires_at + timedelta(seconds=1))
    with pytest.raises(LocalStoreError, match="expired"):
        await local.outbox.pending()
    assert (await local.outbox.push(remote)).applied == 1


async def test_full_journal_keeps_local_identifiers_timing_and_relationship_attribution(pair):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    await local.runs.start(RUN, task="visit")
    [first] = await local.remember(RUN, [{"role": "user", "content": "book"}])
    [second] = await local.short_term.add_messages(RUN, [{"role": "assistant", "content": "when?"}])
    await local.short_term.add_message(RUN, "user", "today")
    place = await local.long_term.add_entity(RUN, "Gardens", "Place", description="At the park")
    stop = await local.long_term.add_entity(RUN, "Pier", "Stop")
    relationship = await local.long_term.add_relationship(
        RUN, place.id, stop.id, "connected with", properties={"route": "river"})
    fact = await local.long_term.add_fact(RUN, "Park", "is", "open")
    preference = await local.long_term.add_preference(RUN, "transport", "boat")
    trace = await local.reasoning.start_trace(RUN, task="book")
    step = await local.reasoning.add_step(RUN, trace.id, action="check", influenced=[place.id])
    call = await local.reasoning.record_tool_call(RUN, step.id, "check", {"time": "today"})
    decision = await local.reasoning.record_decision(
        RUN, chosen="book", entities=[place.id], based_on=[fact.id, first.id, second.id, call.id],
        trace_id=trace.id, level="agent")
    await local.reasoning.complete_trace(RUN, trace.id, success=True)
    run = await local.runs.complete(RUN, success=True)
    pending = await entries(local, ["pending"])
    assert len(pending) == 15
    server._clock = lambda: NOW + timedelta(days=1)
    result = await local.outbox.push(remote)
    assert result.applied == len(pending), result.failures
    for item, space in [(place, "org:"), (stop, "org:"), (fact, "user:sam"), (preference, "user:sam"),
                        (decision, "agent:desk")]:
        [held] = await server.lookup(RUN, item.identifier)
        assert (held.item.id, held.rev, held.space, held.origin) == (item.id, item.rev, space, server.origin)
    [edge] = await server.store.read(
        "MATCH ()-[r {id:$id}]->() RETURN r.createdByAgent AS agent, r.route AS route", {"id": relationship.id})
    assert edge == {"agent": "desk", "route": "river"}
    assert await server.store.read(
        "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity {id:$id}) RETURN c.agentId AS agent",
        {"id": place.id}) == [{"agent": "desk"}]
    remote_run = await server.runs.get(RUN)
    assert (remote_run.started_at, remote_run.completed_at, remote_run.duration_ms) == (
        run.started_at, run.completed_at, run.duration_ms)
    before = await dump(server.store)
    assert await remote.push(pending) == [Ack(e.id, "duplicate") for e in pending]
    assert await dump(server.store) == before


async def test_revision_of_offline_decision_preserves_the_exact_head_and_links(pair):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    first = await local.reasoning.record_decision(RUN, chosen="bus")
    assert (await local.outbox.push(remote)).applied == 1
    second = await local.reasoning.record_decision(RUN, decision_id=first.id, chosen="boat", reason="shorter")
    assert (await local.outbox.push(remote)).applied == 1
    [held] = await server.lookup(RUN, first.identifier)
    assert held.rev == second.rev and held.parent_revs == (first.rev,) and held.item.chosen == "boat"
    [previous] = await server.lookup(RUN, first.identifier, rev=first.rev)
    assert previous.item.chosen == "bus"


async def _pending_links(pair):
    local, server, remote = pair
    old = await server.long_term.add_entity(RUN, "Old", "Place")
    close = await server.long_term.add_entity(RUN, "Close", "Place")
    await local.slices.pull(remote, users=["sam"])
    await local.long_term.add_relationship(RUN, old.id, close.id, "NEAR")
    decision = await local.reasoning.record_decision(RUN, chosen="walk", entities=[old.id])
    return old, close, decision


async def test_pending_links_follow_a_merge(pair):
    local, server, remote = pair
    old, close, decision = await _pending_links(pair)
    survivor = await server.long_term.add_entity(RUN, "New", "Place")
    await server.long_term.merge_duplicate_entities(RUN, old.id, survivor.id)
    report = await local.outbox.push(remote)
    assert report.applied == 2, report.failures
    assert await server.store.read(
        "MATCH (d:Decision {id:$d})-[:ABOUT]->(b:Entity {id:$b})-->(c:Entity {id:$c}) RETURN b.id AS id",
        {"b": survivor.id, "c": close.id, "d": decision.id}) == [{"id": survivor.id}]


async def test_pending_links_do_not_follow_a_deletion(pair):
    local, server, remote = pair
    old, _, _ = await _pending_links(pair)
    await server.forget_memory(RUN, old.identifier, reason="error")
    report = await local.outbox.push(remote)
    assert (report.rejected, report.blocked) == (1, 1)
    assert report.failures[0].error == "forgotten"
    assert not await server.store.read("MATCH (:Entity)-[r]->(:Entity) RETURN r.id", {})


async def test_entity_revision_keeps_the_same_id_and_agent_contribution(pair):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    first = await local.long_term.add_entity(RUN, "Pier", "Place", description="East")
    assert (await local.outbox.push(remote)).applied == 1
    second = await local.long_term.add_entity(RUN, "Pier", "Place", description="West")
    assert (await local.outbox.push(remote)).applied == 1
    [head] = await server.lookup(RUN, first.identifier)
    assert head.rev == second.rev and head.parent_revs == (first.rev,)
    assert head.item.description == "West"
    assert await server.store.read(
        "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity {id:$id}) "
        "RETURN c.agentId AS agent, c.description AS description", {"id": first.id}) == [
            {"agent": "desk", "description": "West"}]


@pytest.mark.parametrize("whole_run", [True, False])
async def test_authorized_deletions_can_be_resent(pair, whole_run):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    [first, _] = await local.remember(RUN, [
        {"role": "user", "content": "old"}, {"role": "assistant", "content": "later"}])
    assert (await local.outbox.push(remote)).applied == 1
    if whole_run:
        await local.forget(RUN)
    else:
        await local.short_term.delete_message(RUN, first.id)
    [pending] = await entries(local, ["pending"])
    assert (await local.outbox.push(remote)).applied == 1
    assert await remote.push([pending]) == [Ack(pending.id, "duplicate")]
    expected = [] if whole_run else [{"value": "later"}]
    assert await server.store.read("MATCH (m:Message) RETURN m.content AS value", {}) == expected


@pytest.mark.parametrize("discard", [True, False])
async def test_rejected_edge_hidden_without_touching_the_endpoints(pair, discard):
    local, server, remote = pair
    a = await server.long_term.add_entity(RUN, "Pier", "Place")
    b = await server.long_term.add_entity(RUN, "Park", "Place")
    await local.slices.pull(remote, users=["sam"])
    edge = await local.long_term.add_relationship(RUN, a.id, b.id, "serves", properties={"route": "water"})

    async def routes(memory):
        return await memory.store.read("MATCH ()-[r {id:$id}]->() RETURN r.route AS route", {"id": edge.id})

    assert await routes(local) == [{"route": "water"}]
    grants = remote.grants
    remote.grants = (Grant("user:sam", "read"),)
    report = await local.outbox.push(remote)
    remote.grants = grants
    assert report.rejected == 1
    assert not await routes(local) and not await routes(server)
    assert await local.long_term.get_entity(RUN, a.id) and await local.long_term.get_entity(RUN, b.id)
    if discard:
        await local.outbox.discard([report.failures[0].id])
        assert not await routes(local) and not await routes(server)
    else:
        await local.outbox.retry([report.failures[0].id])
        assert not await routes(local)
        assert (await local.outbox.push(remote)).applied == 1
        assert await routes(local) == await routes(server) == [{"route": "water"}]


@pytest.mark.parametrize("discard", [True, False])
async def test_rejected_entity_and_contribution_are_quarantined_together(pair, discard):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    scope = Scope("sam", agent_id="desk")
    entity = await local.long_term.add_entity(scope, "Harbor", "Place", description="Water")
    grants = remote.grants
    remote.grants = ()
    report = await local.outbox.push(remote)
    remote.grants = grants
    assert report.rejected == 1
    [failed] = report.failures
    assert await local.store.read(
        "MATCH (n {journalId:$id, space:'quarantine:'}) RETURN count(n) AS n", {"id": failed.id}) == [{"n": 2}]
    with pytest.raises(NotFoundError):
        await local.long_term.get_entity(scope, entity.id)
    if discard:
        await local.outbox.discard([failed.id])
        assert not await local.store.read("MATCH (n {journalId:$id}) RETURN n", {"id": failed.id})
    else:
        await local.outbox.retry([failed.id])
        assert (await local.outbox.push(remote)).applied == 1
        for memory in (local, server):
            assert (await memory.long_term.get_entity(scope, entity.id)).description == "Water"
            assert not await memory.store.read("MATCH (c:Conversation) RETURN c.id", {})


@pytest.mark.parametrize("batch", [1, 500])
async def test_discard_only_cancels_the_selected_blocked_forgets_provisional_tombstone(pair, batch):
    local, server, remote = pair
    first = await server.long_term.add_fact(RUN, "A", "is", "open")
    second = await server.long_term.add_fact(RUN, "B", "is", "open")
    await local.slices.pull(remote, users=["sam"])
    local.config = local.config.with_values({"outbox.batch": batch})
    await local.short_term.add_message(RUN, "user", "blocked")
    for fact in (first, second):
        await local.forget_memory(RUN, fact.identifier, reason="error")
    await local.store.write("CREATE (:Tombstone {id:'other', identifier:'authoritative'})", {})
    before = await dump(server.store)
    remote.grants = ()
    report = await local.outbox.push(remote)
    assert (report.rejected, report.blocked) == (1, 2)
    _, one, two = report.failures
    await local.outbox.discard([one.id])
    held = await local.store.read(
        "MATCH (t:Tombstone) RETURN t.identifier AS id, t.provisionalEntry AS provisional", {})
    assert {(r["id"], r["provisional"]) for r in held} == {
        (second.identifier, two.id), ("authoritative", None)}
    assert await dump(server.store) == before
    assert not await entries(local, ["pending"])


async def test_blocking_by_trace_survives_request_boundaries_and_partial_retry(pair):
    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    local.config = local.config.with_values({"outbox.batch": 1})
    trace = await local.reasoning.start_trace(RUN, "check")
    await local.reasoning.complete_trace(RUN, trace.id, outcome="done")
    start, complete = await entries(local, ["pending"])
    # The server distinguishes a trace chain from the envelope's conversation.
    import json

    await local.store.write("MATCH (j:JournalEntry {id:$id}) SET j.scope=$scope",
                            {"id": complete.id, "scope": json.dumps(dict(complete.scope, conversation_id="other"))})
    grants = remote.grants
    remote.grants = ()
    report = await local.outbox.push(remote)
    assert (report.rejected, report.blocked) == (1, 1)
    assert remote.calls.count("push") == 1
    remote.grants = grants
    await local.outbox.retry([complete.id])
    assert (await local.outbox.push(remote)).blocked == 1
    assert remote.calls.count("push") == 1
    await local.outbox.retry([start.id, complete.id])
    assert (await local.outbox.push(remote)).applied == 2
    assert await server.store.read("MATCH (t:ReasoningTrace) RETURN t.outcome AS result", {}) == [{"result": "done"}]


async def test_expired_cache_retains_trace_dependencies_across_delivery_pages(pair, monkeypatch):
    from neo4j_agent_memory.remote import Ack

    local, _, remote = pair
    info = await local.slices.pull(remote, users=["sam"])
    local.config = local.config.with_values({"outbox.batch": 1})
    trace = await local.reasoning.start_trace(RUN, "check")
    step = await local.reasoning.add_step(RUN, trace.id)
    await local.reasoning.complete_trace(RUN, trace.id, outcome="done")
    await local.reasoning.record_tool_call(Scope("sam", agent_id="desk"), step.id, "check", {})
    monkeypatch.setattr(local, "_clock", lambda: info.expires_at + timedelta(seconds=1))
    delivered = []

    async def push(batch):
        [entry] = batch
        delivered.append(entry.op)
        if entry.op == "reasoning.complete_trace":
            return [Ack(entry.id, "rejected", "invalid")]
        return [Ack(entry.id, "applied")]

    monkeypatch.setattr(remote, "push", push)
    report = await local.outbox.push(remote)
    assert (report.applied, report.rejected, report.blocked) == (2, 1, 1)
    assert delivered == ["reasoning.start_trace", "reasoning.add_step", "reasoning.complete_trace"]
    assert not await local.store.read("MATCH (s:AgentStep) RETURN s.id", {})


async def test_oversized_entry_does_not_prevent_delivery_of_its_valid_prefix(pair, monkeypatch):
    from neo4j_agent_memory import RemoteError
    from neo4j_agent_memory import remote as protocol
    from neo4j_agent_memory.remote import journal_json

    local, server, remote = pair
    await local.slices.pull(remote, users=["sam"])
    await local.short_term.add_message(RUN, "user", "First")
    await local.short_term.add_message(RUN, "user", "Second" * 100)
    first, second = await entries(local, ["pending"])
    monkeypatch.setattr(protocol, "MAX_REQUEST_BYTES", len(journal_json(first)) + 2)
    with pytest.raises(RemoteError) as exc:
        await local.outbox.push(remote)
    assert exc.value.status == 413
    assert [e.id for e in await entries(local, ["pending"])] == [second.id]
    assert [m.content for m in (await server.short_term.get_conversation(RUN)).messages] == ["First"]


async def test_oversized_blocked_operation_does_not_stop_unrelated_delivery(pair, monkeypatch):
    from neo4j_agent_memory import remote as protocol

    local, _, remote = pair
    await local.slices.pull(remote, users=["sam"])
    await local.short_term.add_message(RUN, "user", "First")
    await local.short_term.add_message(RUN, "user", "Dependent" * 100)
    independent = Scope("sam", "independent", agent_id=RUN.agent_id, team_id=RUN.team_id)
    await local.short_term.add_message(independent, "user", "Independent")
    first, blocked, later = await entries(local, ["pending"])
    monkeypatch.setattr(protocol, "MAX_REQUEST_BYTES", len(protocol.journal_json(first)) + len(protocol.journal_json(later)) + 3)
    sent = []

    async def push(batch):
        sent.extend(entry.id for entry in batch)
        return [Ack(entry.id, "rejected", "forbidden") if entry.id == first.id else Ack(entry.id, "applied")
                for entry in batch]

    monkeypatch.setattr(remote, "push", push)
    report = await local.outbox.push(remote)
    assert sent == [first.id, later.id]
    assert (report.applied, report.rejected, report.blocked) == (1, 1, 1)
    assert [entry.id for entry in await entries(local, ["blocked"])] == [blocked.id]
