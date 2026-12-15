"""Erasure rows of #506, including the graph left behind after a whole-user forget."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Memory, Scope, ScopeError, engine, forgetting, keys
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.spaces import grants_user_agent
from support.recording import dump, unchanged
from test_curation_exit import pending_fact, promote, reviewer
from test_curation_moves import props
from test_forget_levels import references, session
from test_forget_user_batched import BatchStore, erasure_record
from test_lookup import missing
from test_revisions import history
from test_snapshot import VocabEmbedder, recovery_store
from test_write_outcome import judge as outcome
from test_write_read_integration import T0, ticking
from test_write_reconcile import judge
from test_write_summarize import summarizer
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply


@pytest.mark.parametrize("first", ["u", "v"])
async def test_publication_depends_on_its_own_sources(store, config, first):
    memory, row, original = await pending_fact(store, config)
    member = await props(store, next(s["id"] for s in row.support if s["agent_id"] == "b"))
    await promote(memory, row)
    identifier = original["identifier"]
    [published] = await memory.lookup(Scope(""), identifier)
    assert published.item.text == original["text"] and published.space == "org:"
    held = await props(store, original["id"])
    assert (await props(store, member["id"]))["mergedInto"] == original["id"]
    for user in (first, "v" if first == "u" else "u"):
        await memory.forget(Scope(user))
        if user == "v" and first == "v":
            assert await memory.lookup(Scope(""), identifier) == [published]
            assert await props(store, original["id"]) == held
            assert not await store.read("MATCH (s:Fact {id:$id}) RETURN s.id", {"id": member["id"]})
            continue
        assert not (await memory.search("Harbor", Scope(""), kinds=["fact"])).hits
        async with unchanged(store):
            await missing(identifier, memory.lookup(Scope(""), identifier))
        assert await store.read("MATCH (p:Proposal) RETURN p.status AS status", {}) == [{"status": "erased"}]
        if user == "u" and first == "u":
            [restored] = await memory.lookup(Scope("v", agent_id="b"), member["identifier"])
            assert restored.space == "agent:b" and restored.item.text == member["text"]
            assert restored.item.merged_into is None
    tombstones = await references(store)
    assert {(t["id"], t["space"]) for t in tombstones if t["id"] in (identifier, member["identifier"])} == {
        (identifier, "org:"), (member["identifier"], "agent:b")}
    assert not await store.read("MATCH (s:Fact) RETURN s.id", {})

    # After both erasures, the original author can propose new evidence without
    # reviving the old approval or the erased identifier.
    fresh = await memory.long_term.add_fact(Scope("u", "new", agent_id="a"), "Harbor Museum", "opens", "tokNew",
                                            level="agent")
    assert fresh.identifier != identifier
    assert (await memory.flush()).stage("curation").written == {"proposals": 1}
    curator = reviewer(memory)
    [proposal] = await curator.review.pending(kind="promotion")
    assert proposal.id != row.id and proposal.item_id == fresh.id
    await curator.review.decide(proposal.id, "promote")
    [hit] = (await memory.search("Harbor", Scope(""), kinds=["fact"])).items()
    assert hit.identifier == fresh.identifier and hit.text == fresh.text
    async with unchanged(store):
        await missing(identifier, memory.lookup(Scope(""), identifier))


async def write_run(memory, user, name):
    scope = Scope(user, f"run-{user}", agent_id="a" if memory.config.agents.enabled else None)
    memory.llm.by_format.update({
        "DistilledV3": items_reply(item("fact", 1, f"{name} uses tokAgent{user}",
                                         subject=name, predicate="uses", object="tokAgent" + user, about_speaker=False)),
        "Extracted": extract_reply([ent(name, "organization", "tokDescription" + user)]),
    })
    await memory.remember(scope, [{"id": f"msg-{user}", "role": "user", "content": f"{name} uses tokMessage{user}"}])
    personal = await memory.long_term.add_fact(scope, name, "uses", "tokPersonal" + user)
    trace = await memory.reasoning.start_trace(scope, "tokTrace" + user)
    await memory.reasoning.complete_trace(scope, trace.id, outcome="tokResult" + user)
    if scope.agent_id:
        shared = await memory.long_term.add_fact(Scope(user, team_id="t"), name, "uses", "tokTeam" + user, level="team")
        assert shared.conversation_id is None
        [seen] = await memory.lookup(Scope("other", team_id="t"), shared.identifier)
        assert seen.space == "team:t" and seen.item == shared
    report = await memory.flush()
    assert report.complete
    for stage in ("distill", "extract", "resolve", "reconcile", "summarize", "outcome"):
        assert report.stage(stage).windows, stage
    return personal


@pytest.mark.parametrize("agents", [False, True], ids=["personal", "agent-team"])
@pytest.mark.parametrize("batch", [None, 1], ids=["transaction", "batched"])
async def test_whole_user_leaves_only_content_free_records(store, config, agents, batch):
    cfg = config.with_values({
        "agents.enabled": agents, "forget.batch_nodes": batch,
        "distill.enabled": True, "distill.prompt": "distill-v3", "extract.enabled": True,
        "resolve.enabled": True, "reconcile.enabled": True, "summarize.enabled": True,
        "summarize.reflect_min_observations": 1, "outcome.enabled": True,
    })
    llm = ScriptedLLM(by_format={"Reconciled": judge(), "Summary": summarizer, "Judged": outcome})
    memory = Memory(store, VocabEmbedder(), cfg, llm=llm, clock=ticking())
    await memory.setup()
    if agents:
        await write_run(memory, "u2", "Weather")
    survivors = await dump(store)
    old = await write_run(memory, "u1", "Pizza")
    before = await dump(store)
    added = [n["props"] for n in before["nodes"] if n not in survivors["nodes"]]
    assert {p["space"] for p in added if "identifier" in p} == (
        {"user:u1", "agent:a", "org:", "team:t"} if agents else {"user:u1"})
    assert old.identifier and old.id in repr(added)
    assert {n["labels"][0] for n in before["nodes"] if n not in survivors["nodes"]} >= {
        "Entity", "Fact", "Message", "Observation", "Reflection", "ReasoningTrace"}
    assert any(p.get("embedding") == memory.embedder.embed_query("Pizza") for p in added)
    tokens = {"tokMessage", "tokDescription", "tokAgent", "tokPersonal", "tokTrace", "tokResult"}
    if agents:
        tokens.add("tokTeam")
        [team] = [p for p in added if p.get("space") == "team:t"]
        assert team["forUserId"] == "u1" and "conversationId" not in team
        assert all(t + "u2" in repr(survivors) for t in tokens)
    assert all(t + "u1" in repr(added) for t in tokens)

    await memory.forget(Scope("u1"), reason="legal", by="operator")
    after = await dump(store)
    [job] = [n["props"] for n in after["nodes"] if n["props"].get("id") == "forget:u1"]
    at = job["erasedAt"]
    assert job == dict(id="forget:u1", workspaceId="", eraseGeneration=1, erasedAt=at,
                       erasedBy="operator", erasureReason="legal")
    targets = {(p["identifier"], p["space"], None) for p in added if "identifier" in p}
    if agents:
        [entity] = [p for p in added if p.get("space") == "org:"]
        [contribution] = [p for p in added if p.get("entityId") == entity["id"]]
        targets.add((entity["identifier"], "org:", contribution["rev"]))
    expected = [dict(id=forgetting.tombstone_id(memory.origin, key, rev), identifier=key, origin=memory.origin,
                     space=space, reason="legal", forgottenBy="operator", forgottenAt=at,
                     **({"rev": rev} if rev else {})) for key, space, rev in targets]
    records = [n["props"] for n in after["nodes"] if n["labels"] == ["Tombstone"]]
    assert sorted(records, key=lambda t: t["id"]) == sorted(expected, key=lambda t: t["id"])

    # Model evidence timestamps advance on each flush. Preserve that metadata intact,
    # and compare all other nodes, vectors and edges with the graph before u1 arrived.
    def evidence(node):
        return node["labels"] == ["PipelineMeta"] and node["props"]["id"].startswith("evidence:")

    assert list(filter(evidence, after["nodes"])) == list(filter(evidence, before["nodes"]))
    remaining = [n for n in after["nodes"] if n["labels"] != ["Tombstone"] and not evidence(n)
                 and n != {"labels": ["PipelineMeta"], "props": job}]
    assert remaining == [n for n in survivors["nodes"] if not evidence(n)]
    assert after["relationships"] == survivors["relationships"]
    assert repr(memory.embedder.embed_query("Pizza")) not in repr(after)
    assert all(t + "u1" not in repr(after) for t in tokens)
    assert old.id not in repr(after) and "run-u1" not in repr(after) and "msg-u1" not in repr(after)

    scope = Scope("u1", "new")
    async with unchanged(store):
        with pytest.raises(ScopeError, match="erased"):
            await memory.short_term.add_message(scope, "user", "tokBackdated", created_at=T0)
    fresh = await memory.long_term.add_fact(scope, old.subject, old.predicate, old.object)
    assert fresh.identifier != old.identifier and fresh.text == old.text
    async with unchanged(store):
        await missing(old.identifier, memory.lookup(scope, old.identifier))
    [found] = await memory.lookup(scope, fresh.identifier)
    assert found.item == fresh


async def test_message_removal_does_not_restore_decision_history(store, config, recovery_store, tmp_path):
    memory = Memory(store, config=config)
    await memory.setup()
    scope = Scope("u1", "run")
    messages = [await memory.short_term.add_message(scope, "user", name) for name in ("first", "second")]
    decision = await memory.reasoning.record_decision(scope, chosen="tokChoice", based_on=[m.id for m in messages])
    identifier = decision.identifier
    for text in ("tokPrivateOne", "tokPrivateTwo", "tokFinal"):
        current = await memory.reasoning.set_decision_outcome(scope, decision.id, text)
    old = await history(store, identifier)
    assert len(old) == 3 and {p.get("outcome") for p in old.values()} == {None, "tokPrivateOne", "tokPrivateTwo"}
    path = tmp_path / "old.jsonl"
    await snapshot_graph(store, path)
    assert await memory.short_term.delete_message(scope, messages[0].id, reason="legal", by="operator")
    assert not await history(store, identifier)
    await restore_graph(recovery_store, path, forgotten=store)
    restored = await history(recovery_store, identifier)
    assert restored.keys() == old.keys() and all(r["emptied"] for r in restored.values())
    copy = Memory(recovery_store, config=config)
    await copy.setup()
    [head] = await copy.lookup(scope, identifier)
    assert head.rev == current.rev and head.item.outcome == "tokFinal"
    for rev in old:
        async with unchanged(recovery_store):
            await missing(identifier, copy.lookup(scope, identifier, rev=rev))
    for db in (store, recovery_store):
        assert "tokPrivate" not in repr(await dump(db))
        assert {t["rev"] for t in await references(db) if t["id"] == identifier} == old.keys()


async def test_unreadable_identifiers_are_indistinguishable(store, config, recovery_store):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    other = Memory(recovery_store, config=config)
    await other.setup()
    assert other.origin != memory.origin
    foreign = await other.long_term.add_fact(Scope("alice"), "Site", "uses", "tokForeign")
    private = await memory.long_term.add_fact(Scope("alice"), "Site", "uses", "tokPrivate")
    removed = await memory.long_term.add_fact(Scope("alice"), "Site", "uses", "tokRemoved")
    await memory.forget_memory(Scope("alice"), removed.identifier, reason="legal")
    scope = Scope("u", "run-u", agent_id="a")
    own = await memory.long_term.add_fact(scope, "Site", "uses", "tokPublic")
    for caller, args in ((memory, (scope,)), (session(memory, grants_user_agent("u", "a")), ())):
        [allowed] = await caller.lookup(*args, own.identifier)
        assert allowed.item == own
        assert all(token not in repr(allowed) for token in ("tokPrivate", "tokRemoved", "tokForeign"))
        async with unchanged(store):
            await missing(own.identifier, caller.lookup(*args, own.identifier, origin=other.origin))
        # Identifiers are opaque strings. Even the unencodable string is absent (ADR 0290).
        for key in (private.identifier, keys.new_identifier(), "", "invalid\ud800", foreign.identifier, removed.identifier):
            async with unchanged(store):
                await missing(key, caller.lookup(*args, key))
            async with unchanged(store):
                await missing(key, caller.forget_memory(*args, key, reason="legal"))
        for call in (caller.lookup(*args, 42), caller.forget_memory(*args, 42, reason="legal")):
            async with unchanged(store):
                with pytest.raises(TypeError, match="identifier must be a string"):
                    await call


async def test_erasure_and_write_actors_cannot_be_forged_or_blank(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("u", "run-u", agent_id="a")
    user = session(memory, grants_user_agent("u", "a"))
    msg = await user.short_term.add_message("user", "tokPrivate")
    fact = await user.long_term.add_fact("Site", "uses", "tokSecret")
    for call in (lambda: user.forget(by="mallory"), lambda: user.short_term.delete_message(msg.id, by="mallory"),
                 lambda: user.forget_memory(fact.identifier, reason="legal", by="mallory")):
        async with unchanged(store):
            with pytest.raises(ValueError, match="by"):
                await call()
    for actor in ("", "  \t"):
        for call in (
            lambda: memory.forget_memory(scope, fact.identifier, reason="legal", by=actor),
            lambda: memory.long_term.add_fact(scope, "Site", "uses", "tokForged", by=actor),
            lambda: memory.agents.create(Scope.workspace(), "b", name="Tester", by=actor),
        ):
            async with unchanged(store):
                with pytest.raises(ValueError, match="by"):
                    await call()


async def test_reclaimed_and_repeated_requests_keep_separate_attribution(store, config):
    cfg = config.with_values({"forget.batch_nodes": 1})
    memory = Memory(BatchStore(store, "u1", fail_after=1), config=cfg, clock=lambda: T0)
    await memory.setup()
    scope = Scope("u1")
    original = await memory.long_term.add_fact(scope, "Site", "uses", "tokFirst")
    with pytest.raises(RuntimeError, match="crash after"):
        await memory.forget(scope, reason="legal", by="original")
    assert (await erasure_record(store, "u1"))["eraseRequestedBy"] == "original"
    now = T0 + timedelta(days=1)
    peer = Memory(store, config=cfg, clock=lambda: now)
    await peer.setup()
    assert await engine.reclaim(peer) == 1
    job = await erasure_record(store, "u1")
    assert (job["erasedAt"], job["erasureReason"], job["erasedBy"]) == (T0, "legal", "original")
    fresh = await peer.long_term.add_fact(scope, "Site", "uses", "tokSecond")
    now += timedelta(days=1)
    await peer.forget(scope, reason="error", by="second")
    job = await erasure_record(store, "u1")
    assert (job["erasedAt"], job["erasureReason"], job["erasedBy"]) == (now, "error", "second")
    assert {(r["id"], r["reason"], r["actor"]) for r in await references(store)} == {
        (original.identifier, "legal", "original"), (fresh.identifier, "error", "second")}
