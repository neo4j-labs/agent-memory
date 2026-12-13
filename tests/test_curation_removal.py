"""An operator can retire a whole group without retaining the former proposal text."""

import pytest

from neo4j_agent_memory import Memory, Scope, VisibilityError, queries as Q
from support.recording import dump


@pytest.mark.parametrize("via_identifier", [False, True])
async def test_removal_retires_members_and_reopens_previous_claim(store, config, via_identifier):
    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    prior = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "weekdays")
    owner = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    member = await memory.long_term.add_fact(Scope("u", agent_id="a"), "Museum", "opens", "daily", level="agent")
    await store.write_batch([
        (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]}),
        ("MATCH (s:Statement {id:$id}), (t:Statement {id:$old}) "
         "SET t.validUntil=$now CREATE (t)-[:SUPERSEDED_BY {closed:true,stage:'curation'}]->(s) "
         "CREATE (p:Proposal {id:'p',status:'promoted',itemId:$id,kind:'fact',supportIds:$ids,"
         "inputs:'private inputs',reviewText:'private text',previousBinding:'private user'})-[:PROPOSES]->(s)",
         {"id": owner.id, "old": prior.id, "now": memory._now(), "ids": [owner.id, member.id]}),
    ])
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await memory.curation.remove(Scope.agent("a"), [owner.id])
    with pytest.raises(ValueError):
        await memory.curation.remove(Scope.workspace(), [owner.id], reason="made up")
    with pytest.raises(ValueError):
        await memory.curation.remove(Scope.workspace(), [owner.id, member.id])
    assert await dump(store) == before
    if via_identifier:
        # A store opened without the feature must still handle its records.
        eraser = Memory(store, config=config)
        await eraser.setup()
        await eraser.forget_memory(Scope(""), owner.identifier, reason="error", by="editor")
    else:
        assert await memory.curation.remove(Scope.workspace(), [owner.id], by="editor") == 1
    [row] = await store.read("MATCH (s:Statement) RETURN s.identifier AS id, s.validUntil AS until", {})
    assert row == {"id": prior.identifier, "until": None}
    [proposal] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS data", {})
    assert proposal["data"]["status"] == "removed" and proposal["data"]["decidedBy"] == "editor"
    assert "private" not in str(proposal)
    retired = await store.read("MATCH (t:Tombstone) WHERE t.rev IS NULL RETURN t.identifier AS id, t.space AS space", {})
    assert {r["id"]: r["space"] for r in retired} == {owner.identifier: "org:", member.identifier: "agent:a"}


@pytest.mark.parametrize("active_revision", [False, True])
async def test_forget_memory_scrubs_pending_summary_copy(store, config, active_revision):
    from test_curation_proposals import W, evidence
    from write_fakes import ScriptedLLM

    settings = {"agents.enabled": True, "curation.enabled": True, "summarize.enabled": True,
                "summarize.reflect_min_observations": 1, "curation.redact": lambda text: text}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"Private text"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await memory.flush()
    rows = await store.read(
        "MATCH (p:Proposal)-[:PROPOSES]->(s) RETURN p.reviewText AS text, s.identifier AS id, s.rev AS rev", {})
    assert len(rows) == 2 and all(r["text"] == "Private text" for r in rows)
    for row in rows:
        await memory.forget_memory(W, row["id"], reason="user_request", rev=row["rev"] if active_revision else None)
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


@pytest.mark.parametrize("active_revision", [False, True])
async def test_forget_one_supporter_updates_the_queue(store, config, active_revision):
    from test_curation_proposals import W, pair

    memory, proposal = await pair(store, config)
    support = proposal.support[1]["id"]
    [item] = await store.read(
        "MATCH (s:Statement {id:$id}) RETURN s.identifier AS id, s.rev AS rev", {"id": support})
    await memory.forget_memory(W, item["id"], reason="error", rev=item["rev"] if active_revision else None)
    [updated] = await memory.review.pending(W, kind="promotion")
    assert updated.inputs["users"] == updated.inputs["agents"] == updated.inputs["runs"] == 1
    assert updated.support == proposal.support[:1]
    assert support not in repr(await store.read("MATCH (p:Proposal) RETURN properties(p) AS props", {}))


async def test_workspace_removal_grants_are_checked_before_the_batch(store, config):
    from neo4j_agent_memory import Grant, Principal, SessionContext

    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    fact = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    second = await memory.long_term.add_fact(Scope("u", agent_id="b"), "Museum", "opens", "daily", level="agent")
    await store.write(Q.CURATION_MERGE_MEMBERS, {"id": fact.id, "ids": [second.id]})

    def reviewer(*permissions):
        return memory.session(SessionContext(
            "review", "", "", memory.origin, Principal("editor", "human"),
            tuple(Grant("org:", permission) for permission in permissions)))

    before = await dump(store)
    for perms in (("read",), ("share", "read"), ("forget",), ("write",)):
        with pytest.raises(VisibilityError):
            await reviewer(*perms).curation.remove([fact.id])
    editor = reviewer("read", "forget")
    with pytest.raises(ValueError, match="by"):
        await editor.curation.remove([fact.id], by="somebody else")
    assert await dump(store) == before
    assert await editor.curation.remove([fact.id]) == 1
    rows = await store.read("MATCH (t:Tombstone) RETURN t.identifier AS id, t.forgottenBy AS editor", {})
    assert {r["id"]: r["editor"] for r in rows} == {fact.identifier:"editor", second.identifier:"editor"}


async def test_team_removal_checks_every_destination_before_deleting(store, config):
    from neo4j_agent_memory import Grant, Principal, SessionContext

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    facts = {}
    for team in ("east", "west"):
        owner = Scope("u", agent_id="desk", team_id=team)
        facts[team] = await memory.long_term.add_fact(owner, "Museum", "opens", team, level="team")
    # Start with curated team records, independently of how a reviewer selected the team.
    await store.write("MATCH (s:Statement) WHERE s.space STARTS WITH 'team:' SET s.curated=true", {})

    def editor(*grants):
        return memory.session(SessionContext(
            "review", "", "", memory.origin, Principal("moderator", "human"), grants)).curation

    ids = [f.id for f in facts.values()]
    east = (Grant("team:east", "read"), Grant("team:east", "forget"))
    before = await dump(store)
    for grants in (east, (*east, Grant("team:west", "read")), (*east, Grant("team:west", "forget")),
                   (*east, Grant("org:", "read"), Grant("org:", "forget"))):
        with pytest.raises(VisibilityError):
            await editor(*grants).remove(ids)
        assert await dump(store) == before
    assert await editor(*east).remove([ids[0], ids[0]], reason="legal") == 1
    assert await store.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": ids[1]}]
    assert await store.read(
        "MATCH (t:Tombstone) RETURN t.identifier AS id, t.space AS space, t.reason AS reason, "
        "t.forgottenBy AS actor, t.forgottenByKind AS kind", {}) == [
        dict(id=facts["east"].identifier, space="team:east", reason="legal", actor="moderator", kind="human")]


@pytest.mark.parametrize("change", ["demote", "attach", "detach", "reassign"])
async def test_removal_rechecks_the_authorized_group_at_commit(store, config, monkeypatch, change):
    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    owner = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    member = await memory.long_term.add_fact(Scope("u", agent_id="a"), "Museum", "opens", "daily", level="agent")
    link = (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]})
    if change in ("detach", "reassign"):
        await store.write(*link)
    commit = memory._write_metadata
    after_peer = []

    async def race(ops):
        if change == "demote":
            await store.write("MATCH (n:Statement {id:$id}) SET n.space='agent:a', n.agentId='a', "
                              "n.rev='moved' REMOVE n.curated", {"id": owner.id})
        elif change == "attach":
            await store.write(*link)
        elif change == "reassign":
            await store.write("MATCH (m:Statement {id:$id}) SET m.space='agent:b', m.agentId='b', m.rev='new'",
                              {"id": member.id})
        else:
            await store.write("MATCH (m:Statement {id:$id})-[r:PROMOTED_FROM]->() DELETE r REMOVE m.mergedInto",
                              {"id": member.id})
        after_peer.append(await dump(store))
        await commit(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    with pytest.raises(ValueError, match="changed"):
        await memory.curation.remove(Scope.workspace(), [owner.id])
    assert after_peer == [await dump(store)]
