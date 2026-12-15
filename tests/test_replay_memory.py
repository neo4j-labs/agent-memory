"""A replay has ordinary destination permissions and may never create a parallel head."""

from dataclasses import replace
from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant, Scope, keys, revisions
from neo4j_agent_memory.outbox import apply
from neo4j_agent_memory.remote import Ack
from support.recording import dump
from support.sync_cases import AGENT, GRANTS, SCOPE, event
from support.sync_cases import NOW, server


def fact(seq=1, *, cid="r", **changes):
    args = dict(subject="Pier", predicate="opens", obj="daily", statement_id="fact",
                identifier=keys.new_identifier(), rev=keys.new_rev(), parentRevs=[])
    return event(seq, "long_term.add_fact", cid=cid, **{**args, **changes})


@pytest.mark.parametrize("cid", ["r", None])
@pytest.mark.parametrize("level", [None, "personal", "agent"])
async def test_ordinary_destination_identity_stamp_and_receipt(store, config, cid, level):
    memory = await server(store, config)
    entry = fact(cid=cid, level=level)
    assert await apply(memory, AGENT, GRANTS, [entry]) == [Ack("1", "applied")]
    [head] = await memory.lookup(SCOPE, entry.args["identifier"])
    assert (head.item.id, head.rev, head.origin) == ("fact", entry.args["rev"], memory.origin)
    assert head.space == ("agent:desk" if level == "agent" else "user:sam")
    [row] = await store.read("MATCH (s:Statement) RETURN properties(s) AS props", {})
    props = row["props"]
    assert props.get("conversationId") == cid and not props.get("curated")
    assert props.get("boundUserId") == ("sam" if level == "agent" else None)
    assert (props["stage"], props["principalId"], props["principalKind"]) == ("explicit", "desk", "agent")
    assert bool(await store.read("MATCH (c:Conversation) RETURN c.id", {})) == bool(cid)
    before = await dump(store)
    assert await apply(memory, AGENT, GRANTS, [entry]) == [Ack("1", "duplicate")]
    assert await apply(memory, AGENT, GRANTS, [replace(entry, id="again")]) == [Ack("again", "duplicate")]
    assert await dump(store) == before


async def test_no_conversation_cannot_bypass_permissions_or_erase_a_user(store, config):
    memory = await server(store, config)
    before = await dump(store)
    for entry, grants in [
        (fact(cid=None, level="agent"), (Grant("user:sam", "write"),)),
        (fact(cid=None), (Grant("agent:desk", "write"),)),
        (fact(cid=None, level="team"), GRANTS),
        (event(1, "forget", cid=None), GRANTS),
    ]:
        assert await apply(memory, AGENT, grants, [entry]) == [Ack("1", "rejected", "forbidden")]
    assert await dump(store) == before


@pytest.mark.parametrize("owner", ["other-user", "other-agent", "another-team"])
async def test_create_with_inaccessible_identity_is_duplicate_even_when_retired(store, config, owner):
    memory = await server(store, config)
    scope, level = {
        "other-user": (Scope("other", "else", agent_id="desk"), "personal"),
        "other-agent": (Scope("sam", "else", agent_id="other"), "agent"),
        "another-team": (Scope("sam", "else", agent_id="desk", team_id="other"), "team"),
    }[owner]
    private = await memory.long_term.add_fact(scope, "Private", "opens", "daily", level=level)
    create = fact(identifier=private.identifier)
    for retired in (False, True):
        if retired:
            await memory.forget_memory(scope, private.identifier, reason="error")
        before = await dump(store)
        assert await apply(memory, AGENT, GRANTS, [create]) == [Ack("1", "duplicate")]
        for probe in [fact(identifier=private.identifier, parentRevs=[private.rev]),
                      event(1, "forget_memory", identifier=private.identifier, reason="error")]:
            assert await apply(memory, AGENT, GRANTS, [probe]) == [Ack("1", "rejected", "unknown_identifier")]
        assert await dump(store) == before


@pytest.mark.parametrize("space", ["org:", "agent:desk", "agent:*"])
async def test_tombstones_do_not_reveal_a_space_after_read_revocation(store, config, space):
    memory = await server(store, config)
    if space == "org:":
        item = await memory.long_term.add_entity(SCOPE, "Pier", "Place")
    else:
        item = await memory.long_term.add_fact(SCOPE, "Pier", "opens", "daily", level="agent")
    await memory.forget_memory(SCOPE, item.identifier, reason="error")
    before = await dump(store)
    revoked = (Grant("user:sam", "write"),)
    create = fact(identifier=item.identifier)
    revise = fact(identifier=item.identifier, parentRevs=[item.rev])
    assert await apply(memory, AGENT, revoked, [create]) == [Ack("1", "duplicate")]
    assert await apply(memory, AGENT, revoked, [revise]) == [Ack("1", "rejected", "unknown_identifier")]
    assert await apply(memory, AGENT, (*revoked, Grant(space, "read")), [create]) == [
        Ack("1", "rejected", "forgotten")]
    assert await dump(store) == before


async def test_receiving_applies_a_child_and_rejects_a_divergent_branch(store, config):
    memory = await server(store, config)
    parent = fact()
    assert await apply(memory, AGENT, GRANTS, [parent]) == [Ack("1", "applied")]
    identifier, original = parent.args["identifier"], parent.args["rev"]
    child = fact(2, identifier=identifier, obj="on weekdays", parentRevs=[original])
    assert await apply(memory, AGENT, GRANTS, [child]) == [Ack("2", "applied")]
    [head] = await memory.lookup(SCOPE, identifier)
    assert head.item.text == "Pier opens on weekdays" and head.rev == child.args["rev"]
    assert head.parent_revs == (original,) and head.conflict is None
    before = await dump(store)
    stale_child = fact(3, identifier=identifier, obj="at night", parentRevs=[original])
    assert await apply(memory, AGENT, GRANTS, [stale_child]) == [Ack("3", "rejected", "conflict")]
    assert await apply(memory, AGENT, GRANTS, [child]) == [Ack("2", "duplicate")]
    assert await dump(store) == before
    await memory.forget_memory(SCOPE, identifier, reason="error")
    assert await apply(memory, AGENT, GRANTS, [child]) == [Ack("2", "rejected", "forgotten")]


async def test_resolves_all_existing_heads_but_never_creates_another(store, config):
    memory = await server(store, config)
    parent = fact()
    assert await apply(memory, AGENT, GRANTS, [parent]) == [Ack("1", "applied")]
    identifier = parent.args["identifier"]
    assert await revisions.revise(memory, "Fact", identifier,
                                  {"text": "peer", "rev": "other", "parentRevs": ["earlier"]}) == "branched"
    before = await dump(store)
    for rev, reason in [("earlier", "stale"), ("new", "conflict")]:
        changed = fact(2, identifier=identifier, rev=rev, parentRevs=[parent.args["rev"]])
        assert await apply(memory, AGENT, GRANTS, [changed]) == [Ack("2", "rejected", reason)]
    assert await dump(store) == before
    resolution = fact(3, identifier=identifier, rev="resolved", parentRevs=[parent.args["rev"], "other"])
    assert await apply(memory, AGENT, GRANTS, [resolution]) == [Ack("3", "applied")]
    [head] = await memory.lookup(SCOPE, identifier)
    assert head.rev == "resolved" and head.conflict is None


async def test_changed_statement_id_or_space_cannot_redirect_a_revision(store, config):
    memory = await server(store, config)
    saved = await memory.long_term.add_fact(SCOPE, "Road", "is", "open", statement_id="fact")
    before = await dump(store)
    for changes in [dict(statement_id="other"), dict(level="agent")]:
        bad = fact(identifier=saved.identifier, parentRevs=[saved.rev], **changes)
        assert await apply(memory, AGENT, GRANTS, [bad]) == [Ack("1", "rejected", "conflict")]
    assert await dump(store) == before


async def test_losing_a_head_race_rolls_back_the_receipt(store, config, monkeypatch):
    from neo4j_agent_memory import _replay

    memory = await server(store, config)
    parent = fact()
    assert await apply(memory, AGENT, GRANTS, [parent]) == [Ack("1", "applied")]
    identifier, original = parent.args["identifier"], parent.args["rev"]
    child = fact(2, identifier=identifier, obj="on weekdays", parentRevs=[original])
    preflight = _replay._revision
    committed = None

    async def race(*args):
        nonlocal committed
        result = await preflight(*args)
        if committed is None:
            assert await revisions.revise(memory, "Fact", identifier, {
                "text": "peer", "rev": "peer", "parentRevs": [original]}) == "applied"
            committed = await dump(store)
        return result

    monkeypatch.setattr(_replay, "_revision", race)
    assert await apply(memory, AGENT, GRANTS, [child]) == [Ack("2", "rejected", "conflict")]
    assert await dump(store) == committed


async def test_unbound_tool_call_never_reads_a_trace(store, config, monkeypatch):
    memory = await server(store, config)

    async def refused(query, params):
        pytest.fail("an out-of-scope tool call read the graph")

    monkeypatch.setattr(memory, "_read", refused)
    call = event(1, "reasoning.record_tool_call", step_id="s", tool_call_id="call", tool_name="echo",
                 arguments={}, created_at=NOW.isoformat())
    for changes in [dict(user_id="unbound"), dict(agent_id="other"), dict(team_id="other")]:
        forged = replace(call, scope={**call.scope, **changes})
        assert await apply(memory, AGENT, GRANTS, [forged]) == [Ack("1", "rejected", "forbidden")]
    for user, reason in [("*", "invalid"), ("   ", "forbidden"), ("partial*", "invalid")]:
        forged = replace(call, scope={**call.scope, "user_id": user})
        assert await apply(memory, AGENT, (Grant("user:*", "write"),), [forged]) == [
            Ack("1", "rejected", reason)]


async def test_bad_step_blocks_other_conversations_on_the_trace_and_dependent_tools(store, config):
    memory = await server(store, config)
    batch = [
        event(1, "reasoning.add_step", trace_id="t", step_id="s", created_at=NOW.isoformat()),
        event(2, "reasoning.complete_trace", cid="second", trace_id="t", completed_at=NOW.isoformat()),
        event(3, "reasoning.record_tool_call", cid="third", step_id="s", tool_call_id="call",
              created_at=NOW.isoformat(), tool_name="test", arguments={}),
        event(4, cid="other"),
    ]
    assert await apply(memory, AGENT, GRANTS, batch) == [
        Ack("1", "rejected", "unknown_identifier"), Ack("2", "blocked", "blocked"),
        Ack("3", "blocked", "blocked"), Ack("4", "applied")]


async def test_run_start_and_old_and_future_bounds(store, config):
    memory = await server(store, config)
    await memory.runs.start(SCOPE, started_at=NOW)
    before = await dump(store)
    for time in (NOW - timedelta(seconds=1), NOW + timedelta(seconds=301)):
        assert await apply(memory, AGENT, GRANTS, [event(1, created_at=time.isoformat())]) == [
            Ack("1", "rejected", "invalid")]
    assert await dump(store) == before
    for i, time in enumerate((NOW - timedelta(days=30), NOW + timedelta(seconds=300)), start=2):
        assert await apply(memory, AGENT, GRANTS, [event(i, cid=f"other-{i}", created_at=time.isoformat())]) == [
            Ack(str(i), "applied")]


async def test_relationship_properties_are_checked_before_replaying_references(store, config):
    memory = await server(store, config)
    before = await dump(store)
    args = dict(source_id="a", target_id="b", relationship_type="KNOWS", references={"a": "x", "b": "y"})
    # A valid property map reaches the missing endpoints. Reserved fields fail at decoding.
    ordinary = event(1, "long_term.add_relationship", properties={"since": 2024}, **args)
    assert await apply(memory, AGENT, GRANTS, [ordinary]) == [Ack("1", "rejected", "unknown_identifier")]
    for name in (*sorted(keys.RESERVED_RELATIONSHIP_PROPERTIES), "journalId", "syncState", "priorSpace",
                 "sliceId", "pulledAt", "pendingLinks", "curated", "promotedFrom", "identifier", "rev", "parentRevs",
                 "origin", "by", "scope", "session_id", "agent_id", "user_id", "workspace_id", "team_id"):
        entry = event(1, "long_term.add_relationship", properties={name: None}, **args)
        assert await apply(memory, AGENT, GRANTS, [entry]) == [Ack("1", "rejected", "invalid")], name
    assert await dump(store) == before


async def test_seal_disappears_from_all_three_caches_after_erasure(store, config, tmp_path):
    from contextlib import AsyncExitStack
    from types import SimpleNamespace

    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user_agent
    from support.sync_cases import local_cache

    now = NOW

    def clock():
        nonlocal now
        now += timedelta(milliseconds=1)
        return now

    source = await server(store, config.with_values({"agents.enabled": True, "curation.direct_writes": True}), clock=clock)
    private = "Replacement lid seal for the Blender B9"

    class Peer:
        def __init__(self, user, agent, team):
            self.principal = Principal(agent, "agent")
            self.grants = grants_user_agent(user, agent, team)
            self.scope = Scope(user, "chat-" + agent, agent_id=agent, team_id=team)

        async def identify(self):
            return SimpleNamespace(origin=source.origin, agent_id=self.principal.id)

        async def push(self, batch):
            return await apply(source, self.principal, self.grants, batch, team_id=self.scope.team_id)

        async def pull(self, request, path):
            info = await source.slices.export(self.principal.id, principal=self.principal, grants=self.grants,
                                              users=request.users, pinned=request.pinned, budget=request.budget,
                                              personal_vectors=request.personal_vectors, path=path)
            assert "forUserId" not in path.read_text()
            return info

    async with AsyncExitStack() as stack:
        peers = [Peer("alice", "support", "care"), Peer("bob", "research", "care"),
                 Peer("alice", "billing", "finance")]
        caches = []
        for peer in peers:
            cache = await local_cache(config, tmp_path / (peer.principal.id + ".rl"), clock=clock, outbox=True)
            caches.append(await stack.enter_async_context(cache))
        cache, peer = caches[0], peers[0]
        await cache.slices.pull(peer, users=["alice"])
        support = cache.session(SessionContext("chat-support", "alice", "support", cache.origin, peer.principal,
                                               peer.grants, team_id="care"))
        sole = await support.long_term.add_entity("Seal S-12", "product", description=private)
        await support.long_term.add_entity("Pump", "product", description="Private pump")
        await support.long_term.add_entity("Cap", "product", description="Private cap")
        pushed = await cache.outbox.push(peer)
        assert pushed.applied == 3, pushed.failures
        assert await store.read(
            "MATCH (c:EntityContribution {entityId:$id}) RETURN c.forUserId AS served, c.agentId AS agent, "
            "c.runIds AS runs", {"id": sole.id}) == [dict(served="alice", agent="support", runs=["chat-support"])]
        await source.long_term.add_entity(peers[1].scope, "Pump", "product", description="Bob's pump")
        await source.long_term.add_entity(Scope(""), "Cap", "product", description="Official cap")
        for erased in (False, True):
            if erased:
                await source.forget(Scope("alice"))
            for cache, peer in zip(caches, peers):
                await cache.slices.pull(peer, users=[peer.scope.user_id])
            for memory in [source, *caches]:
                found = await memory.store.read("MATCH (e:Entity) RETURN e.name AS name, e.description AS value", {})
                expected = {"Pump": "Bob's pump", "Cap": "Official cap"}
                if not erased:
                    expected["Seal S-12"] = private
                assert {row["name"]: row["value"] for row in found} == expected
                if erased:
                    assert private not in str(await dump(memory.store))
                    assert not await memory.store.read(
                        "MATCH (c:EntityContribution {forUserId:'alice'}) RETURN c.id", {})
