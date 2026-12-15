"""Curation rows of #506. See test_curation_redact for row 9 and test_curation_proposals for row 12."""

import pytest

from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace, grants_workspace_admin
from support.curation_scenarios import W, evidence, reviewer, scripted
from support.recording import dump, unchanged
from test_curation_exit import pending_fact
from test_curation_moves import props
from test_curation_proposals import ORG
from test_lookup import missing


def actor(memory, name, grants, *, user="", agent=""):
    return memory.session(SessionContext(
        "desk", user, agent, memory.origin, Principal(name, "human"), grants, team_id="t"))


async def test_agent_and_team_sharing_do_not_grant_workspace_review(store, config):
    memory, row, original = await pending_fact(store, config)
    assert row.text == original["text"] and row.inputs["agents"] == 2
    ua = grants_user_agent("u", "a")
    for caller, args in (
        (actor(memory, "u", ua, user="u", agent="a"), ()),
        (actor(memory, "wide", grants_agent_wide("a"), agent="a"), ()),
        (actor(memory, "u", (*ua, Grant("agent:a", "share")), user="u", agent="a"), ()),
        (memory, (Scope.agent("a"),)),
    ):
        async with unchanged(store):
            with pytest.raises(VisibilityError, match="share permission required on org"):
                await caller.review.pending(*args, kind="promotion")
        for level in ("workspace", "team"):
            async with unchanged(store):
                with pytest.raises(VisibilityError, match="share permission required on org"):
                    await caller.review.decide(*args, row.id, "promote", level=level)

    team_only = (Grant("org:", "read"), Grant("agent:a", "read"), Grant("team:t", "share"))
    no_team = tuple(g for g in grants_workspace() if not g.space.startswith("team:"))
    for grants, space in ((team_only, "org"), (no_team, "team")):
        async with unchanged(store):
            with pytest.raises(VisibilityError, match=f"share permission required on {space}"):
                await reviewer(memory, grants, team="t").review.decide(row.id, "promote", level="team")


async def test_review_membership_cannot_supply_missing_evidence_or_actor(store, config):
    memory, row, original = await pending_fact(store, config)
    limited = actor(memory, "limited", ORG)
    [masked] = await limited.review.pending(kind="promotion")
    assert masked.id == row.id and masked.text is None and len(masked.support) == 2
    assert all(s["text"] is None for s in masked.support) and "Harbor" not in repr(masked)
    for item, error in ((row.id, VisibilityError), ("unknown", NotFoundError)):
        async with unchanged(store):
            with pytest.raises(error):
                await limited.review.decide(item, "promote")
    promoter = actor(memory, "promoter", grants_workspace())
    assert await promoter.review.pending(kind="promotion") == [row]
    assert {s["text"] for s in row.support} == {original["text"]}
    async with unchanged(store):
        with pytest.raises(ValueError, match="by"):
            await promoter.review.decide(row.id, "promote", by="mallory")


async def test_team_curator_cannot_probe_or_demote_other_spaces(store, config):
    memory, row, original = await pending_fact(store, config)
    member = next(s for s in row.support if s["agent_id"] == "b")
    assert (await props(store, member["id"]))["space"] == "agent:b"
    await actor(memory, "promoter", grants_workspace()).review.decide(row.id, "promote", reason="verified")
    assert (await props(store, original["id"]))["space"] == "org:"
    limited = actor(memory, "team", (Grant("team:t", "read"), Grant("team:t", "share")))
    for key in (original["id"], member["id"], "unknown"):
        async with unchanged(store):
            with pytest.raises(NotFoundError, match="^unknown memory id$"):
                await limited.curation.demote([key], reason="unverified")

    demoter = actor(memory, "demoter", grants_workspace())
    assert await demoter.curation.demote([original["id"]], reason="recheck") == 1
    [decision] = await store.read(
        "MATCH (p:Proposal) RETURN p.decidedBy AS who, p.reason AS why, "
        "p.demotedBy AS demoter, p.demotionReason AS reason", {})
    assert decision == dict(who="promoter", why="verified", demoter="demoter", reason="recheck")
    await memory.flush()
    [again] = await demoter.review.pending(kind="promotion")
    await actor(memory, "promoter", grants_workspace()).review.decide(again.id, "promote", reason="confirmed")
    await actor(memory, "admin", grants_workspace_admin()).curation.remove([original["id"]], reason="legal")
    records = {n["props"]["id"]: n["props"] for n in (await dump(store))["nodes"] if "Proposal" in n["labels"]}
    assert set(records) == {row.id, again.id} and records[row.id]["demotedBy"] == "demoter"
    for record in records.values():
        assert record["decidedBy"] == "promoter" and record["removedBy"] == "admin"
        assert record["status"] == "removed" and record["removalReason"] == "legal"
        # Free-form review reasons are scrubbed on removal.
        assert "reason" not in record and "demotionReason" not in record


@pytest.mark.parametrize("level", ["workspace", "team"])
@pytest.mark.parametrize("chosen,user", [("a", "u"), ("b", "v")], ids=["representative", "member"])
async def test_only_reviewed_wording_is_public_until_its_author_is_forgotten(store, config, level, chosen, user):
    words = {"a": "Acme is open tokAlpha", "b": "Acme is open tokBravo"}
    memory = await scripted(store, config, wordings=words, extra={"curation.promote_at": .6})
    await evidence(memory, "u", "a", verdict="success")
    await evidence(memory, "v", "b", verdict="success")
    assert (await memory.flush()).complete
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.score >= .6 and row.wordings_differ
    support = {s["agent_id"]: s for s in row.support}
    assert {a: s["text"] for a, s in support.items()} == words
    assert support["a"]["id"] == row.item_id
    original = await props(store, row.item_id)
    assert original["conversationId"] == "run-a" and original["messageIndex"] is not None
    reader = actor(memory, "reader", grants_user_agent("w", "c", "t"), user="w", agent="c")
    assert not (await reader.search("Acme", kinds=["fact"])).hits
    promoter = actor(memory, "promoter", grants_workspace())
    async with unchanged(store):
        with pytest.raises(ValueError, match="wording"):
            await promoter.review.decide(row.id, "promote", level=level)
    await promoter.review.decide(row.id, "promote", level=level, wording=support[chosen]["id"])
    identifier = original["identifier"]
    [hit] = (await reader.search("Acme", kinds=["fact"])).items()
    [found] = await reader.lookup(identifier)
    space = "org:" if level == "workspace" else "team:t"
    assert found.space == space and hit == found.item
    assert (hit.subject, hit.predicate, hit.object, hit.text) == ("Acme", "is", "open", words[chosen])
    assert hit.id == row.item_id and hit.conversation_id is None
    assert not {"messageIndex", "conversationId"} & (await props(store, row.item_id)).keys()
    assert {a for a, text in words.items() if text in repr((hit, found))} == {chosen}
    assert all(t not in repr((hit, found)) for t in ("run-a", "run-b", "confidential"))
    assert (await memory.search("Acme", Scope(""), kinds=["fact"])).items() == ([hit] if level == "workspace" else [])

    await memory.forget(Scope(user))
    assert not (await reader.search("Acme", kinds=["fact"])).hits
    async with unchanged(store):
        await missing(identifier, reader.lookup(identifier))
    graph = await dump(store)
    assert words[chosen] not in repr(graph)
    [decision] = [n["props"] for n in graph["nodes"] if "Proposal" in n["labels"]]
    assert decision["status"] == "erased" and not decision["supportIds"] and "textFrom" not in decision
    assert [n["props"]["space"] for n in graph["nodes"] if "Tombstone" in n["labels"]
            and n["props"]["identifier"] == identifier and "rev" not in n["props"]] == [space]


@pytest.mark.parametrize("enabled", [False, True])
async def test_workspace_fact_requires_direct_writes_and_authority(store, config, enabled):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": enabled}))
    await memory.setup()
    admin = actor(memory, "admin", grants_workspace_admin())
    for caller, args, token, allowed in (
        (admin, (), "tokAdmin", enabled), (reviewer(memory), (), "tokMember", False),
        (memory, (Scope(""),), "tokOrg", enabled), (memory, (W,), "tokWide", False),
    ):
        call = caller.long_term.add_fact(*args, "Acme", "uses", token, level="workspace")
        if allowed:
            item = await call
            [head] = await memory.lookup(Scope(""), item.identifier)
            assert head.space == "org:" and head.item.text == f"Acme uses {token}"
        else:
            async with unchanged(store):
                with pytest.raises(VisibilityError):
                    await call
    facts = (await memory.search("Acme", Scope(""), kinds=["fact"])).items()
    assert {f.object for f in facts} == ({"tokAdmin", "tokOrg"} if enabled else set())
