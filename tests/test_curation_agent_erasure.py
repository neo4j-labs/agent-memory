"""An erasure must reach the review queue, including its indirect dependencies."""

from copy import deepcopy
import json

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, VisibilityError, engine, queries as Q
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.write import curation_eligibility as eligibility
from support.curation_scenarios import differing, reviewer, scripted
from support.recording import dump
from test_curation_erasure_barrier import _candidates
from test_curation_exit import reader, visibility
from test_curation_precision import BY_ID, run_case
from test_curation_proposals import W, evidence, pair
from test_forget_levels import session
from write_fakes import ScriptedLLM


async def test_agent_forget_scrubs_pending_and_rejected_summary_copies(store, config):
    settings = {"agents.enabled": True, "curation.enabled": True, "summarize.enabled": True,
                "summarize.reflect_min_observations": 1, "curation.redact": lambda text: text}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"agent-only summary"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert {r.item_kind for r in rows} == {"observation", "reflection"}
    assert all(r.text == "agent-only summary" for r in rows)
    await memory.review.decide(W, rows[0].id, "reject", reason="private review note")

    # Erasure must still work after an operator switches curation off.
    eraser = Memory(store, config=config.with_values({"agents.enabled": True}))
    await eraser.setup()
    await eraser.forget(Scope.agent("a"))
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})
    assert await store.read("MATCH (m:Message) RETURN m.id AS id", {}) == [{"id": "m-run-a"}]


@pytest.mark.parametrize("agent", ["a", "b"])
async def test_agent_forget_retires_or_rescores_the_whole_group(store, config, agent):
    memory, row = await pair(store, config)
    await memory.forget(Scope.agent(agent))
    proposals = await store.read("MATCH (p:Proposal) RETURN properties(p) AS props", {})
    if agent == "a":
        assert not proposals
        return
    [survivor] = await memory.review.pending(W, kind="promotion")
    assert survivor.id != row.id
    with pytest.raises(NotFoundError):
        await memory.review.decide(W, row.id, "promote")
    assert survivor.support == row.support[:1]
    assert survivor.score == pytest.approx(.24)
    assert survivor.inputs["users"] == survivor.inputs["agents"] == survivor.inputs["runs"] == 1
    assert survivor.inputs["agent_ids"] == ["a"]
    assert row.support[1]["id"] not in repr(proposals)
    assert len(proposals[0]["props"]["supportRevs"]) == 1


async def _compared(store, config, denial):
    memory = await _candidates(store, config)
    scope = Scope("other", "withdrawn", agent_id="third")
    fact = await memory.long_term.add_fact(scope, "Acme", "is", "open", level="agent")
    await store.write(
        "MATCH (f:Statement {id:$id}), (e:Entity {name:'Acme'}) "
        "SET f.space='org:', f.curated=true, f.denial=$denial, f.text='sensitive comparison' "
        "REMOVE f.boundUserId MERGE (f)-[:ABOUT]->(e)", {"id": fact.id, "denial": denial})
    await engine.run_stage(memory, "curation", W)
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.target_id == fact.id and row.target_name == "sensitive comparison"
    assert row.inputs["contradicts_curated"] == int(denial)
    return memory, row


@pytest.mark.parametrize("denial", [False, True])
async def test_existing_review_cannot_disclose_or_decide_a_withdrawn_comparison(store, config, denial):
    memory, row = await _compared(store, config, denial)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
    assert not await memory.review.pending(W, kind="promotion")
    for action in ("reject", "promote"):
        with pytest.raises(ValueError, match="no longer pending"):
            await memory.review.decide(W, row.id, action)
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}
    assert not await memory.review.pending(W, kind="promotion")


async def test_comparison_must_still_be_a_live_curated_fact(store, config):
    memory, row = await _compared(store, config, True)
    await store.write("MATCH (s:Statement {id:$id}) SET s.space='agent:third'", {"id": row.target_id})
    assert not await memory.review.pending(W, kind="promotion")
    with pytest.raises(ValueError, match="no longer pending"):
        await memory.review.decide(W, row.id, "reject")


async def test_erasing_a_merged_contributor_hides_the_comparison(store, config):
    memory, row = await _compared(store, config, False)
    member = await memory.long_term.add_fact(
        Scope("peer", "support", agent_id="fourth"), "Acme", "is", "open", level="agent")
    await store.write(Q.CURATION_MERGE_MEMBERS, {"id": row.target_id, "ids": [member.id]})
    assert await memory.review.pending(W, kind="promotion")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:peer"})
    assert not await memory.review.pending(W, kind="promotion")
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}


@pytest.mark.parametrize("event", ["forget", "revise", "close"])
async def test_transaction_rechecks_a_compared_fact(store, config, monkeypatch, event):
    memory, row = await _compared(store, config, True)
    [record] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS proposal", {})
    original = memory._write_metadata

    async def race(ops):
        if event == "forget":
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
        elif event == "revise":
            await store.write("MATCH (s:Statement {id:$id}) SET s.rev='changed'", {"id": row.target_id})
        else:
            await store.write("MATCH (s:Statement {id:$id}) SET s.validUntil=$now",
                              {"id": row.target_id, "now": memory._now()})
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    assert not await eligibility.commit(memory, record["proposal"], [
        ("MATCH (p:Proposal {id:$id}) SET p.status='promoted'", {"id": row.id}),
        (Q.QUOTA_CHARGE, {"id": "curation:test", "amount": 1, "limit": 10}),
    ])
    assert not await store.read("MATCH (p:Proposal {status:'promoted'}) RETURN p", {})
    assert not await store.read("MATCH (p:PipelineMeta {id:'curation:test'}) RETURN p", {})


async def test_erasing_a_supporter_preserves_the_curated_contradiction(store, config):
    memory, row = await _compared(store, config, True)
    await memory.forget(Scope.agent("b"))
    [survivor] = await memory.review.pending(W, kind="promotion")
    assert survivor.target_id == row.target_id
    assert survivor.inputs["contradicts_curated"] == 1
    assert survivor.inputs["blocked"] == ["agents", "users", "contradicts_curated"]


@pytest.mark.parametrize(("level", "erase"), [
    ("workspace", "user"), ("workspace", "conversation"), ("workspace", "message"),
    ("redacted", "user"), ("team", "user"), ("team-then-workspace", "user"), ("existing", "user"),
])
async def test_erasure_removes_private_wording_from_every_space(store, config, level, erase):
    email = "visitor@example.test"
    case = deepcopy(BY_ID["agents-2-users-2"])
    case["items"]["private"] = dict(case["items"]["open"], text="Harbor Museum opens at nine for " + email)
    case["runs"][0]["messages"][0]["items"] = ["private"]
    if level == "existing":
        # Publish before the second report so a later proposal targets the existing fact.
        case["runs"][0]["seed"] = True
    if level == "redacted":
        config = config.with_values({"curation.redact": lambda text: text.replace(email, "visitor-only")})
    memory = await run_case(store, config.with_values({"context.statements": True}), case)
    [proposal] = await memory.review.pending(W, kind="promotion")
    actor = reviewer(memory, team="blue")
    await actor.review.decide(proposal.id, "promote", reason=email, wording=proposal.item_id,
                              level="team" if level.startswith("team") else "workspace")
    if level == "team-then-workspace":
        await actor.curation.promote([proposal.item_id])
    [held] = await store.read("MATCH (s:Statement {id:$id}) RETURN properties(s) AS item",
                              {"id": proposal.target_id or proposal.item_id})
    item = held["item"]
    assert ("visitor-only" if level == "redacted" else email) in item["text"]
    inside, outside = reader(memory, "blue"), reader(memory)
    await visibility(inside, item, "team:blue" if level == "team" else "org:")
    if level == "team":
        await visibility(outside, item, None)
    if level == "workspace":
        await store.write("MATCH (m:Statement)-[:PROMOTED_FROM]->(n:Statement) CREATE (m)-[:RESTATES]->(n)", {})
    if erase == "message":
        assert await memory.short_term.delete_message(Scope("u", "run-0"), "message-0-0", by="operator")
    elif erase == "conversation":
        await memory.forget(Scope("u", "run-0"), by="operator")
    else:
        await memory.forget(Scope("u"), by="operator")

    graph = await dump(store)
    assert email not in repr(graph) and "visitor-only" not in repr(graph)
    assert not any(n for n in graph["nodes"] if "MemoryRevision" in n["labels"])
    decisions = [n["props"] for n in graph["nodes"] if "Proposal" in n["labels"]]
    assert len(decisions) == (2 if level in ("team-then-workspace", "existing") else 1)
    for decision in decisions:
        assert decision["status"] == "erased" and decision["erasedBy"] == "operator"
        assert decision["inputs"] == "{}" and not decision["supportIds"] and not decision["supportRevs"]
        assert not {"previousBinding", "reviewText", "reason", "priorPromotion", "previousConversation",
                    "previousMessageIndex", "demotionReason"} & decision.keys()
    assert await store.read(
        "MATCH (t:Tombstone {identifier:$id}) WHERE t.rev IS NULL RETURN t.space AS space, t.forgottenBy AS actor",
        {"id": item["identifier"]}) == [{"space": item["space"], "actor": "operator"}]
    for caller in (inside, outside):
        await visibility(caller, item, None)
        assert item["id"] not in (await caller.context("Harbor")).sources
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope("u", agent_id="b", team_id="blue"), item["identifier"])


async def test_member_loss_preserves_every_property_and_revision_of_the_publication(store, config):
    memory, proposal = await pair(store, config)
    await memory.review.decide(W, proposal.id, "promote")
    [group] = await store.read(
        "MATCH (m:Statement)-[:PROMOTED_FROM]->(n:Statement) RETURN n.identifier AS owner, m.identifier AS member", {})

    async def publication():
        graph = await dump(store)
        nodes = [n for n in graph["nodes"] if n["props"].get("identifier") == group["owner"]]
        ids = {n["props"]["id"] for n in nodes}
        return nodes, [r for r in graph["relationships"] if r["type"] != "PROMOTED_FROM"
                       and (r["aid"] in ids or r["bid"] in ids)]

    before = await publication()
    assert len(before[0]) == 2
    await memory.forget(Scope("lee"))
    assert await publication() == before
    assert await store.read("MATCH (t:Tombstone {identifier:$id}) RETURN t.rev AS rev",
                            {"id": group["member"]}) == [{"rev": None}]
    [record] = await store.read("MATCH (p:Proposal) RETURN p.supportIds AS ids, p.inputs AS inputs", {})
    assert record["ids"] == [proposal.item_id]
    assert json.loads(record["inputs"])["agent_ids"] == ["a"]


@pytest.mark.parametrize("users", [("sue",), ("sue", "kim")])
async def test_surviving_own_evidence_controls_demotion_and_history(store, config, users):
    memory, proposal = await pair(store, config)
    await memory.review.decide(W, proposal.id, "promote")
    [original] = await store.read(
        "MATCH (n:Statement {id:$id})-[:EARLIER_REVISION]->(r:MemoryRevision) "
        "RETURN n.identifier AS identifier, r.rev AS rev", {"id": proposal.item_id})
    for user in users:
        await evidence(memory, user, "a", run=user)
        support = ("CREATE (n)-[:RESTATES]->(:Statement:Fact {id:'peer',identifier:'peer',space:'org:',rev:'r'})"
                   "-[:EXTRACTED_FROM]->(m)" if len(users) == 1 else "CREATE (n)-[:EXTRACTED_FROM]->(m)")
        await store.write("MATCH (n:Statement {id:$id}), (m:Message {id:$message}) " + support,
                          {"id": proposal.item_id, "message": "m-" + user})
    # Add a second historical revision and keep the representative's evidence
    # separate from the other agent, whose user is Lee.
    await store.write(
        "MATCH (s:Statement {id:$id}) CREATE (s)-[:EARLIER_REVISION]->(:MemoryRevision "
        "{id:'earlier',identifier:s.identifier,rev:'earlier',head:false,text:'original private wording'})",
        {"id": proposal.item_id})
    eraser = Memory(store, config=config)
    await eraser.setup()
    await eraser.forget(Scope("sam"), reason="legal", by="operator")
    [record] = await store.read("MATCH (p:Proposal) RETURN p.previousBinding AS user, p.inputs AS inputs", {})
    assert record["user"] == ("sue" if len(users) == 1 else None)
    assert json.loads(record["inputs"])["users"] == len(users) + 1
    assert not await store.read("MATCH (r:MemoryRevision) RETURN r", {})
    marks = await store.read(
        "MATCH (t:Tombstone {identifier:$identifier}) RETURN t.rev AS rev, t.reason AS reason, "
        "t.forgottenBy AS actor, t.space AS space", original)
    assert len(marks) == 2 and {r["rev"] for r in marks} == {original["rev"], "earlier"}
    assert all((r["actor"], r["reason"], r["space"]) == ("operator", "legal", "org:") for r in marks)
    assert await memory.curation.demote(W, [proposal.item_id], reason="Check hours") == 1
    [result] = await memory.lookup(Scope("sue", agent_id="a"), original["identifier"])
    assert result.space == "agent:a" and result.item.conversation_id is None
    visitor = Scope("stranger", agent_id="a")
    if len(users) == 1:
        with pytest.raises(NotFoundError):
            await memory.lookup(visitor, original["identifier"])
    else:
        assert await memory.lookup(visitor, original["identifier"])


@pytest.mark.parametrize("erase", ["conversation", "message"])
async def test_session_erasure_requires_user_permission_and_attributes_the_tombstone(store, config, erase):
    memory = await scripted(store, config)
    await evidence(memory, "u", "a", run="run-u")
    await evidence(memory, "v", "b")
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    await memory.review.decide(W, proposal.id, "promote")
    [owner] = await store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.identifier AS id", {"id": proposal.item_id})

    async def delete(grants):
        actor = session(memory, grants)
        if erase == "conversation":
            await actor.forget(reason="error")
        else:
            assert await actor.short_term.delete_message("m-run-u", reason="error")

    before = await dump(store)
    grants = grants_user_agent("u", "a")
    with pytest.raises(VisibilityError):
        await delete(tuple(g for g in grants if g.permission != "forget"))
    assert await dump(store) == before
    await delete(grants)
    assert await store.read(
        "MATCH (t:Tombstone {identifier:$id}) RETURN t.rev AS rev, t.forgottenBy AS actor, "
        "t.forgottenByKind AS kind, t.reason AS reason", owner) == [
        {"rev": None, "actor": "operator", "kind": "human", "reason": "error"}]


@pytest.mark.parametrize("stop", ["proposal", "publication", "binding"])
async def test_interrupted_publication_erasure_resumes_to_the_same_store(store, config, tmp_path, monkeypatch, stop):
    memory, proposal = await pair(store, config)
    await memory.review.decide(W, proposal.id, "promote", reason="private rationale")
    [owner] = await store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.identifier AS identifier", {"id": proposal.item_id})
    if stop == "binding":
        # The prior binding can be the only surviving pointer to the source user.
        await store.write("MATCH (s:Statement {identifier:$identifier})-[r:EXTRACTED_FROM]->() "
                          "DELETE r REMOVE s.conversationId", owner)
    before = tmp_path / "publication.jsonl"
    await snapshot_graph(store, before)
    now = memory._now()
    config = config.with_values({"forget.batch_nodes": 1})

    async def reset():
        await store.write("MATCH (n) DETACH DELETE n", {})
        eraser = Memory(store, config=config, clock=lambda: now)
        await eraser.setup()
        await restore_graph(store, before)
        await eraser.setup()
        return eraser

    eraser = await reset()
    await eraser.forget(Scope("sam"), reason="legal", by="operator")
    expected = await dump(store)
    eraser = await reset()
    write = eraser._forget.write_erasure

    async def interrupt(job, ops, **kwargs):
        await write(job, ops, **kwargs)
        if stop in ("proposal", "binding"):
            crash = any(params.get("changes", {}).get("status") == "erased" for _, params in ops)
        else:
            crash = any(q == Q.TOMBSTONE_RECORD and any(r["identifier"] == owner["identifier"]
                        for r in params["rows"]) for q, params in ops)
        if crash:
            raise RuntimeError("interrupted after commit")

    monkeypatch.setattr(eraser._forget, "write_erasure", interrupt)
    with pytest.raises(RuntimeError, match="interrupted after commit"):
        await eraser.forget(Scope("sam"), reason="legal", by="operator")
    assert "private rationale" not in repr(await dump(store))
    if stop == "binding":
        assert not await store.read("MATCH (s:Statement {identifier:$identifier}) RETURN s.id AS id", owner)
    assert await engine.reclaim(Memory(store, config=config)) == 1
    assert await dump(store) == expected


@pytest.mark.parametrize("erase", ["user", "conversation"])
async def test_private_source_reaches_unbound_explicit_publication(store, config, erase):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    source = Scope("sam", "private-run", agent_id="a")
    fact = await memory.long_term.add_fact(source, "Pier", "opens", "Monday", level="agent")
    await memory.review.release(W, [fact.id])
    await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    await memory.review.decide(W, row.id, "promote", by="alice", reason="personal note")
    [published] = await memory.lookup(W, fact.identifier)
    assert published.item.conversation_id is None
    assert await eligibility.owners_for(memory, dict(kind="fact", supportIds=[fact.id],
                                                     supportRevs=[published.rev])) == {"sam"}
    await memory.forget(Scope("sam", "private-run" if erase == "conversation" else None), by="bob")
    with pytest.raises(NotFoundError):
        await memory.lookup(W, fact.identifier)
    [record] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS props", {})
    props = record["props"]
    assert props["status"] == "erased" and props["decidedBy"] == "alice" and props["erasedBy"] == "bob"
    assert props["erasedAt"] >= props["decidedAt"]
    assert not {"previousConversation", "previousMessageIndex", "reason"} & props.keys()
    assert await store.read("MATCH (t:Tombstone {identifier:$id}) RETURN t.rev AS rev",
                            {"id": fact.identifier}) == [{"rev": None}]


async def test_statement_and_private_run_can_share_an_id_during_backfill_and_recount(store, config):
    from neo4j_agent_memory.schema.v2 import backfill_support

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    fact = await memory.long_term.add_fact(Scope("sam", "same", agent_id="a"), "Pier", "opens", "Monday",
                                            level="agent", statement_id="same")
    await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    await memory.review.decide(W, row.id, "promote")
    await store.write("MATCH (:Proposal)-[r:SUPPORTED_BY]->() DELETE r", {})
    await backfill_support(store)
    links = ("MATCH (p:Proposal)-[:SUPPORTED_BY]->(s) RETURN s.id AS id, s:Conversation AS run, "
             "s:Statement AS member ORDER BY run")
    members = [{"id": "same", "run": False, "member": True}]
    assert await store.read(links, {}) == members + [{"id": "same", "run": True, "member": False}]
    await evidence(memory, "lee", "a", run="remaining")
    await store.write("MATCH (s:Statement {id:'same'}), (m:Message {id:'m-remaining'}) "
                      "CREATE (s)-[:EXTRACTED_FROM]->(m)", {})
    await memory.forget(Scope("sam"))
    assert await store.read(links, {}) == members
    await memory.curation.demote(W, [fact.id], reason="Updated")
    [restored] = await memory.lookup(Scope("lee", agent_id="a"), fact.identifier)
    assert restored.item.conversation_id is None


@pytest.mark.parametrize("level", ["workspace", "team", "team-then-workspace"])
async def test_erasing_chosen_wording_tombstones_the_representative(store, config, level):
    memory, proposal = await differing(store, config)
    actor = reviewer(memory, team="blue")
    chosen = proposal.support[1]["id"]
    await actor.review.decide(proposal.id, "promote", wording=chosen,
                              level="workspace" if level == "workspace" else "team")
    if level == "team-then-workspace":
        await actor.curation.promote([proposal.item_id])
    [published] = await store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.identifier AS identifier, s.text AS text, s.space AS space",
        {"id": proposal.item_id})
    assert published["text"] == "Acme is open."
    eraser = Memory(store, config=config.with_values({"forget.batch_nodes": 1}))
    await eraser.setup()
    await eraser.forget(Scope("lee"))
    graph = await dump(store)
    assert "Acme is open." not in repr(graph)
    assert not [n for n in graph["nodes"] if "Statement" in n["labels"]]
    decisions = [n["props"] for n in graph["nodes"] if "Proposal" in n["labels"]]
    assert len(decisions) == (2 if level == "team-then-workspace" else 1)
    assert all(p["status"] == "erased" and not p["supportIds"] and "textFrom" not in p for p in decisions)
    assert await store.read(
        "MATCH (t:Tombstone {identifier:$id}) WHERE t.rev IS NULL RETURN t.space AS space",
        {"id": published["identifier"]}) == [{"space": published["space"]}]
    with pytest.raises(NotFoundError):
        await memory.lookup(W, published["identifier"])


async def test_surviving_member_needs_fresh_proposal_after_wording_erasure(store, config):
    memory, old = await differing(store, config)
    await evidence(memory, "jo", "c", verdict="success")
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    assert proposal.id != old.id and len(proposal.support) == 3
    chosen = next(m for m in proposal.support if m["agent_id"] == "b")
    peer = next(m for m in proposal.support if m["agent_id"] == "c")
    await memory.review.decide(W, proposal.id, "promote", wording=chosen["id"])
    await memory.forget(Scope("lee"))
    assert "Acme is open." not in repr(await dump(store))
    assert await store.read(
        "MATCH (s:Statement) RETURN s.id AS id, s.mergedInto AS merged", {}) == [{"id": peer["id"], "merged": None}]
    assert not await memory.review.pending(W, kind="promotion")
    await memory.flush()
    [fresh] = await memory.review.pending(W, kind="promotion")
    assert fresh.id != proposal.id and fresh.item_id == peer["id"] and not fresh.wordings_differ
