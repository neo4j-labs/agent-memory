"""An operator can retire a whole group without retaining the former proposal text."""

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, StaleError, VisibilityError, queries as Q
from support.curation_scenarios import assert_failed_removal, assert_stale_removal
from support.recording import RecordingStore, dump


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
    assert proposal["data"]["status"] == "removed" and proposal["data"]["removedBy"] == "editor"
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


@pytest.mark.parametrize("level", ["team", "workspace", "team-then-workspace"])
async def test_forget_published_summary_revision_scrubs_every_review_copy(store, config, level):
    from test_curation_exit import reviewer
    from test_curation_proposals import W, evidence
    from write_fakes import ScriptedLLM

    settings = {"agents.enabled": True, "curation.enabled": True, "summarize.enabled": True,
                "summarize.reflect_min_observations": 1, "curation.redact": lambda text: text}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"Private text"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await memory.flush()
    session = reviewer(memory, team="red")
    pending = await memory.review.pending(W, kind="promotion")
    assert {row.item_kind for row in pending} == {"observation", "reflection"}
    for row in pending:
        await session.review.decide(row.id, "promote", level="workspace" if level == "workspace" else "team")
        if level == "team-then-workspace":
            await session.curation.promote([row.item_id])
    summaries = await store.read(
        "MATCH (n:Observation|Reflection) WHERE n.curated=true RETURN n.identifier AS id, n.rev AS rev", {})
    assert len(summaries) == 2
    for item in summaries:
        await memory.forget_memory(W, item["id"], rev=item["rev"], reason="legal", by="editor")
        with pytest.raises(NotFoundError):
            await memory.lookup(W, item["id"])
    records = await store.read("MATCH (p:Proposal) RETURN properties(p) AS p", {})
    assert len(records) == (4 if level == "team-then-workspace" else 2)
    for record in records:
        props = record["p"]
        assert props["status"] == "erased" and props["erasedBy"] == "editor"
        assert props["decidedBy"] == "curator" and props["erasedAt"] >= props["decidedAt"]
        assert "Private text" not in str(props) and "previousBinding" not in props
    assert await store.read("MATCH (t:Tombstone) RETURN count(t.rev) AS total", {}) == [{"total": 2}]
    before = await dump(store)
    for item in summaries:
        await memory.forget_memory(W, item["id"], rev=item["rev"], reason="error")
    assert await dump(store) == before


async def test_forget_curated_head_keeps_history_and_releases_members(store, config):
    from test_curation_proposals import W, pair

    memory, proposal = await pair(store, config)
    [owner, member] = [s["id"] for s in proposal.support]
    [source] = await store.read("MATCH (s:Statement {id:$id}) RETURN s.identifier AS id, s.rev AS rev", {"id": owner})
    [peer] = await store.read("MATCH (s:Statement {id:$id}) RETURN properties(s) AS props", {"id": member})
    await memory.review.decide(W, proposal.id, "promote")
    [published] = await memory.lookup(W, source["id"])
    assert published.rev != source["rev"]
    # The publication can have closed a different workspace fact.
    await store.write(
        "MATCH (n:Statement {id:$id}) CREATE (:Statement:Fact {id:'earlier',space:'org:',validUntil:$at})"
        "-[:SUPERSEDED_BY {closed:true,stage:'curation'}]->(n)", {"id": owner, "at": memory._now()})
    await memory.forget_memory(W, source["id"], rev=published.rev, reason="legal")
    with pytest.raises(NotFoundError):
        await memory.lookup(W, source["id"])
    [earlier] = await memory.lookup(W, source["id"], rev=source["rev"])
    assert earlier.rev == source["rev"]
    assert await store.read("MATCH (s:Statement {id:$id}) RETURN properties(s) AS props", {"id": member}) == [peer]
    assert await store.read("MATCH (s:Statement {id:'earlier'}) RETURN s.validUntil AS until", {}) == [{"until": None}]
    assert await store.read("MATCH (p:Proposal) RETURN p.status AS status", {}) == [{"status": "erased"}]
    assert await store.read("MATCH (t:Tombstone) RETURN t.identifier AS id, t.rev AS rev", {}) == [
        {"id": source["id"], "rev": published.rev}]


async def test_forgetting_earlier_revision_leaves_current_publication_intact(store, config):
    from test_curation_proposals import W, pair

    memory, row = await pair(store, config)
    [source] = await store.read("MATCH (s:Statement {id:$id}) RETURN s.identifier AS id, s.rev AS rev",
                                {"id": row.item_id})
    await memory.review.decide(W, row.id, "promote")
    [published] = await memory.lookup(W, source["id"])
    await memory.forget_memory(W, source["id"], rev=source["rev"], reason="user_request")
    assert list(await memory.lookup(W, source["id"])) == [published]
    assert await store.read("MATCH (p:Proposal) RETURN p.status AS status", {}) == [{"status": "promoted"}]
    assert await store.read("MATCH (s:Statement)-[:PROMOTED_FROM]->(t:Statement) "
                            "RETURN s.mergedInto AS owner, t.id AS id", {}) == [{"owner": row.item_id, "id": row.item_id}]


async def test_forgetting_published_revision_rechecks_owner_at_commit(store, config, monkeypatch):
    from test_curation_proposals import W, pair

    memory, row = await pair(store, config)
    await memory.review.decide(W, row.id, "promote")
    [current] = await store.read("MATCH (s:Statement {id:$id}) RETURN s.identifier AS id, s.rev AS rev",
                                 {"id": row.item_id})
    peer = Memory(store, config=memory.config)
    await peer.setup()
    commit = store.write_guarded
    after_peer = []

    async def race(guards, ops):
        await peer.curation.demote(W, [row.item_id], reason="withdraw")
        after_peer.append(await dump(store))
        await commit(guards, ops)

    monkeypatch.setattr(store, "write_guarded", race)
    with pytest.raises(ValueError, match="changed") as error:
        await memory.forget_memory(W, current["id"], rev=current["rev"], reason="legal")
    assert isinstance(error.value, StaleError)
    assert after_peer == [await dump(store)]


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
    with pytest.raises(VisibilityError, match="forget permission required on team space"):
        await editor(*east, Grant("team:west", "read")).remove(ids)
    for grants in (east, (*east, Grant("team:west", "forget")),
                   (*east, Grant("org:", "read"), Grant("org:", "forget"))):
        with pytest.raises(NotFoundError, match="^unknown memory id$"):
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
    peer = Memory(store, config=memory.config)
    await peer.setup()
    commit = store.write_guarded
    after_peer = []

    async def race(guards, ops):
        if change == "demote":
            await store.write("MATCH (n:Statement {id:$id}) SET n.space='agent:a', n.agentId='a', "
                              "n.rev='moved' REMOVE n.curated", {"id": owner.id})
        elif change == "attach":
            await peer._write_metadata([link])
        elif change == "reassign":
            await store.write("MATCH (m:Statement {id:$id}) SET m.space='agent:b', m.agentId='b', m.rev='new'",
                              {"id": member.id})
        else:
            await store.write("MATCH (m:Statement {id:$id})-[r:PROMOTED_FROM]->() DELETE r REMOVE m.mergedInto",
                              {"id": member.id})
        after_peer.append(await dump(store))
        await commit(guards, ops)

    monkeypatch.setattr(store, "write_guarded", race)
    with pytest.raises(ValueError, match="changed") as error:
        await memory.curation.remove(Scope.workspace(), [owner.id])
    assert isinstance(error.value, StaleError)
    assert after_peer == [await dump(store)]


async def _removal_request(store, config, operation):
    # A four-method store reports the failure after another writer has changed the evidence.
    wrapper = RecordingStore(store)
    memory = Memory(wrapper, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
    }))
    await memory.setup()
    owner = await memory.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    member = await memory.long_term.add_fact(Scope("u", agent_id="a"), "Museum", "opens", "daily", level="agent")
    link = (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]})
    await store.write(*link)

    async def peer_change(*, restore=False):
        if operation == "published-head":
            await store.write("MATCH (s:Statement {id:$id}) SET s.rev=$rev",
                              {"id": owner.id, "rev": owner.rev if restore else "edited"})
        elif restore:
            await store.write(*link)
        else:
            await store.write("MATCH (m:Statement {id:$id})-[r:PROMOTED_FROM]->() DELETE r REMOVE m.mergedInto",
                              {"id": member.id})

    if operation == "remove":
        request = memory.curation.remove(Scope.workspace(), [owner.id])
    else:
        rev = owner.rev if operation == "published-head" else None
        request = memory.forget_memory(Scope.workspace(), owner.identifier, rev=rev, reason="legal")
    return wrapper, request, peer_change


@pytest.mark.parametrize(("operation", "message"), [
    ("remove", "curated item or membership changed before removal"),
    ("identifier", "curated item or membership changed before removal"),
    ("published-head", "curated revision changed before forget"),
])
async def test_removal_stale_transaction_outcome(store, config, monkeypatch, operation, message):
    wrapper, request, peer_change = await _removal_request(store, config, operation)
    await assert_stale_removal(wrapper, monkeypatch, request, peer_change, message)


@pytest.mark.parametrize("operation", ["remove", "identifier", "published-head"])
async def test_removal_failed_transaction_outcome(store, config, monkeypatch, operation):
    wrapper, request, peer_change = await _removal_request(store, config, operation)
    await assert_failed_removal(wrapper, monkeypatch, request, peer_change)


async def test_remove_scrubs_reasons_and_preserves_each_decision(store, config):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_workspace_admin
    from test_curation_proposals import W, pair

    memory, row = await pair(store, config)

    def actor(name):
        return memory.session(SessionContext(
            "desk", "", "", memory.origin, Principal(name, "human"), grants_workspace_admin()))

    async def record(proposal):
        [found] = await store.read("MATCH (p:Proposal {id:$id}) RETURN properties(p) AS p", {"id": proposal.id})
        return found["p"]

    await actor("alice").review.decide(row.id, "promote", reason="first note")
    original = await record(row)
    await actor("bob").curation.demote([row.item_id], reason="second note")
    demoted = await record(row)
    assert demoted["decidedBy"] == "alice" and demoted["reason"] == "first note"
    assert demoted["decidedAt"] == original["decidedAt"]
    assert demoted["demotedBy"] == "bob" and demoted["demotionReason"] == "second note"
    assert demoted["decidedByKind"] == demoted["demotedByKind"] == "human"
    assert demoted["demotedAt"] >= demoted["decidedAt"]
    await memory.flush()
    [again] = await memory.review.pending(W, kind="promotion")
    await actor("alice").review.decide(again.id, "promote", reason="third note")
    second = await record(again)
    await actor("carol").curation.remove([again.item_id], reason="legal")
    for proposal, before in ((row, demoted), (again, second)):
        removed = await record(proposal)
        for field in ("decidedBy", "decidedByKind", "decidedAt", "demotedBy", "demotedByKind", "demotedAt"):
            assert removed.get(field) == before.get(field)
        assert removed["status"] == "removed" and removed["removalReason"] == "legal"
        assert removed["removedBy"] == "carol" and removed["removedByKind"] == "human"
        assert removed["removedAt"] >= second["decidedAt"]
        assert not {"previousConversation", "previousMessageIndex", "previousBinding", "reviewText",
                    "score", "reason", "demotionReason"} & removed.keys()
        assert removed["inputs"] == "{}" and not removed["supportIds"] and not removed["supportRevs"]
