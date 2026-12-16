"""The permissions table is independent of grant expansion and the read-filter implementation."""

from collections import Counter
from contextlib import asynccontextmanager

import pytest

from neo4j_agent_memory import (
    Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError, engine, keys,
)
from neo4j_agent_memory.spaces import (
    check, grant_admin, grants_agent_wide, grants_org_read, grants_team_writer, grants_user,
    grants_user_agent, grants_workspace, grants_workspace_admin,
)
from support.entity_merges import references
from support.recording import RecordingStore, dump
from write_fakes import LearnLLM

U, V, A, B, EMPTY, T, T2, ORG = SPACES = (
    "user:U", "user:V", "agent:A", "agent:B", "agent:", "team:T", "team:T2", "org:",
)
GRANTS = {
    "agent": grants_user_agent("U", "A"),
    "agent-team": grants_user_agent("U", "A", "T"),
    "user": grants_user("U"),
    "user-team": grants_user("U", "T"),
    "wide": grants_agent_wide("A"),
    "wide-team": grants_agent_wide("A", "T"),
    "member": grants_workspace(),
    "admin": grants_workspace_admin(),
    "reader": grants_org_read(),
    "admin-mark": grant_admin(),
    "team-writer": grants_team_writer("T"),
}
# Columns are write, forget, share and full memory read. Run-only access
# to users' spaces does not entitle the reader to personal statements.
MEMBER_FORGET = {A, B, EMPTY, T, T2}
MEMBER_READ = {A, B, EMPTY, T, T2, ORG}
MEMBER_SHARE = {U, V, A, B, EMPTY, T, T2, ORG}
TABLE = {
    "agent": ({U, A}, {U}, set(), {U, A, ORG}),
    "agent-team": ({U, A}, {U}, set(), {U, A, ORG, T}),
    "user": ({U}, {U}, set(), {U, ORG}),
    "user-team": ({U}, {U}, set(), {U, ORG, T}),
    "wide": (set(), set(), set(), {A, ORG}),
    "wide-team": (set(), set(), set(), {A, ORG, T}),
    "member": (set(), MEMBER_FORGET, MEMBER_SHARE, MEMBER_READ),
    "admin": ({ORG}, MEMBER_FORGET | {ORG}, MEMBER_SHARE, MEMBER_READ),
    "reader": (set(), set(), set(), {ORG}),
    "admin-mark": ({ORG}, set(), set(), {ORG}),
    "team-writer": ({T}, set(), set(), {T}),
}
W = Scope.workspace()
ACTOR = ("operator", "human")


def context(role, *, user="U", agent="A", team="T", origin="test", cid="c"):
    return SessionContext(cid, user, agent, origin, Principal(*ACTOR), grants=GRANTS[role], team_id=team)


def session(memory, role, **kwargs):
    return memory.session(context(role, origin=memory.origin, **kwargs))


def test_every_permission_on_every_seed_space():
    assert GRANTS.keys() == TABLE.keys()
    for role, columns in TABLE.items():
        for space in SPACES:
            for permission, allowed in zip(("write", "forget", "share"), columns):
                if space in allowed:
                    check(context(role), permission, space)
                else:
                    with pytest.raises(VisibilityError):
                        check(context(role), permission, space)
            if space.startswith("agent:"):
                assert not all(space in allowed for allowed in columns), (role, space)
        if role in ("agent", "agent-team", "wide", "wide-team"):
            assert T not in columns[0] and T2 not in columns[0]


async def enabled(store, config, *, direct_writes=False):
    settings = config.with_values({"agents.enabled": True, "curation.direct_writes": direct_writes})
    memory = Memory(store, config=settings, llm=LearnLLM())
    await memory.setup()
    return memory


async def test_each_explicit_write_destination(store, config):
    memory = await enabled(store, config)
    # Vary the address on the session without changing its grants.
    for role, (writes, _, _, _) in TABLE.items():
        for space, level, address in (
            (U, "personal", {}), (V, "personal", {"user": "V"}), (A, "agent", {}),
            (B, "agent", {"agent": "B"}), (T, "team", {}), (T2, "team", {"team": "T2"}),
        ):
            view = session(memory, role, **address, cid=f"{role}-{space}")
            calls = [(view.long_term.add_fact, ("ticket", "needs", "reply"), {}),
                     (view.reasoning.record_decision, (), {"chosen": "reply"})]
            if level != "agent":
                calls.append((view.long_term.add_preference, ("support", "email"), {}))
            before = await dump(store)
            for method, args, kwargs in calls:
                if space in writes:
                    item = await method(*args, **kwargs, level=level)
                    assert await store.read("MATCH (s:Statement {id:$id}) RETURN s.space AS space", {"id": item.id}) == [
                        {"space": space}]
                else:
                    with pytest.raises(VisibilityError):
                        await method(*args, **kwargs, level=level)
            if space not in writes:
                assert await dump(store) == before, (role, space)


async def draft(memory, agent):
    scope = Scope("U", "trace-" + agent, agent_id=agent or None)
    trace = await memory.reasoning.start_trace(scope, "Locate a parcel")
    step = await memory.reasoning.add_step(scope, trace.id, action="Check shipment")
    await memory.reasoning.record_tool_call(scope, step.id, "track", {}, result="in transit", status="success")
    await memory.reasoning.complete_trace(scope, trace.id, success=True)
    await memory.runs.complete(scope, success=True)
    job = await memory.skills.distill(W, agent_id=agent)
    report = await engine.run_stage(memory, "skills", W, [job.id])
    assert not report.failed
    return (await memory.skills.job(W, job.id)).skill_id


async def seeded(memory, space, index):
    if space == ORG:
        return (await memory.long_term.add_entity(Scope("U", agent_id="A"), "item-" + str(index), "Object")).identifier
    if space == EMPTY:
        sid = await draft(memory, "")
        await memory.skills.publish(W, sid, audience="agent")
        [row] = await memory.store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS id", {"id": sid})
        return row["id"]
    kind, key = space.split(":")
    scope = Scope(key if kind == "user" else "U", agent_id=key if kind == "agent" else "A",
                  team_id=key if kind == "team" else None)
    item = await memory.long_term.add_fact(scope, "parcel", "needs", "update", level=None if kind == "user" else kind)
    if kind == "agent":
        await memory.review.release(W, [item.id])
    return item.identifier


@asynccontextmanager
async def expected_tombstones(store, identifier, space, reason):
    """Whole forget also retires each contribution to a seeded workspace entity."""
    async def records():
        return Counter((r["id"], r["rev"], r["space"], r["reason"]) for r in await references(store))

    expected = await records()
    expected[identifier, None, space, reason] += 1
    if space == ORG:
        contributions = await store.read(
            "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(:Entity {identifier:$id}) RETURN c.rev AS rev",
            {"id": identifier})
        assert contributions and all(c["rev"] for c in contributions)
        expected.update((identifier, c["rev"], space, reason) for c in contributions)
    yield
    assert await records() == expected


async def test_forget_needs_full_read_and_forget_on_each_item(store, config):
    memory = await enabled(store, config)
    for space in SPACES:
        identifier = await seeded(memory, space, 0)
        before = await dump(store)
        permitted = []
        for role, (_, forget, _, reads) in TABLE.items():
            view = session(memory, role)
            if space in forget:
                permitted.append(view)
                continue
            # Unreadable identifiers are indistinguishable from missing ones.
            error = VisibilityError if space in reads else NotFoundError
            with pytest.raises(error):
                await view.forget_memory(identifier, reason="legal")
        assert await dump(store) == before, space
        for index, view in enumerate(permitted):
            if index:
                identifier = await seeded(memory, space, index)
            async with expected_tombstones(store, identifier, space, "legal"):
                await view.forget_memory(identifier, reason="legal")


@pytest.mark.parametrize("direct_writes", [False, True])
@pytest.mark.parametrize(("role", "user", "agent"), [
    ("user", "U", ""), ("agent", "U", "A"), ("wide", "", "A"), ("admin-mark", "", ""),
])
async def test_merge_refused_before_store_access(store, config, direct_writes, role, user, agent):
    recording = RecordingStore(store)
    memory = await enabled(recording, config, direct_writes=direct_writes)
    writer = session(memory, "agent").long_term
    source = await writer.add_entity("parcel", "Object")
    target = await writer.add_entity("package", "Object")
    await writer.add_relationship(source.id, target.id, "RELATED_TO")
    before = await dump(store)
    recording.calls.clear()
    with pytest.raises(VisibilityError, match="share.*org"):
        await session(memory, role, user=user, agent=agent).long_term.merge_duplicate_entities(source.id, target.id)
    assert recording.calls == []
    assert await dump(store) == before
    assert await memory.review.pending(W) == []


@pytest.mark.parametrize("direct_writes", [False, True])
@pytest.mark.parametrize("role", ["member", "admin"])
async def test_workspace_merge_and_undo(store, config, direct_writes, role):
    memory = await enabled(store, config, direct_writes=direct_writes)
    source = await memory.long_term.add_entity(Scope("U"), "parcel", "Object")
    target = await memory.long_term.add_entity(Scope("U"), "package", "Object")
    view = session(memory, role, user="", agent="")
    merged = await view.long_term.merge_duplicate_entities(source.id, target.id)
    assert merged.id == target.id and source.name in merged.aliases
    assert (await memory.long_term.get_entity(Scope("U"), source.id)).merged_into == target.id
    await view.review.unmerge(source.id)
    assert (await view.long_term.get_entity(source.id)).merged_into is None
    assert source.name not in (await view.long_term.get_entity(target.id)).aliases


@pytest.mark.parametrize("direct_writes", [False, True])
async def test_merge_program_scopes(store, config, direct_writes):
    memory = await enabled(store, config, direct_writes=direct_writes)
    entities = memory.long_term
    source = await entities.add_entity(Scope("U"), "parcel", "Object")
    target = await entities.add_entity(Scope("U"), "package", "Object")
    before = await dump(store)
    for scope in (W, Scope.agent("A")):
        with pytest.raises(VisibilityError):
            await entities.merge_duplicate_entities(scope, source.id, target.id)
    scopes = [Scope("U"), Scope("U", agent_id="A")]
    if direct_writes:
        scopes.append(Scope(""))
    else:
        with pytest.raises(VisibilityError, match="direct_writes"):
            await entities.merge_duplicate_entities(Scope(""), source.id, target.id)
    assert await dump(store) == before
    for scope in scopes:
        await entities.merge_duplicate_entities(scope, source.id, target.id)
        assert (await entities.get_entity(W, source.id)).merged_into == target.id
        await memory.review.unmerge(W, source.id)


async def test_review_and_publication_permissions(store, config):
    memory = await enabled(store, config)
    await memory.agents.create(W, "A", name="Delivery")
    sid = await draft(memory, "A")
    for role, (_, _, share, _) in TABLE.items():
        view = session(memory, role)
        item = await memory.long_term.add_fact(Scope("U", agent_id="A"), "ticket", "requires", "reply", level="agent")
        before = await dump(store)
        if ORG in share:
            assert (await view.review.release([item.id])).released == (item.id,)
        else:
            with pytest.raises(VisibilityError):
                await view.review.release([item.id])
        for audience, space in (("agent", A), ("workspace", ORG)):
            if space in share:
                published = await view.skills.publish(sid, audience=audience)
                assert published.space == space and published.status == "published"
                assert (await view.skills.unpublish(sid)).status == "unpublished"
            else:
                with pytest.raises(VisibilityError):
                    await view.skills.publish(sid, audience=audience)
        if ORG not in share:
            assert await dump(store) == before, role


@pytest.mark.parametrize("by", ["", "  \t"])
async def test_blank_by_refused_before_writing(store, config, by):
    memory = await enabled(store, config.with_values({"agents.enabled": True, "curation.enabled": True}))
    scope = Scope("U", "c", agent_id="A")
    fact = await memory.long_term.add_fact(scope, "parcel", "needs", "tracking", statement_id="held")
    await memory.agents.create(W, "A", name="Delivery")
    sid = await draft(memory, "A")
    before = await dump(store)
    calls = [
        (memory.long_term.add_fact, (scope, "ticket", "needs", "reply"), {}),
        (memory.long_term.add_fact, (scope, "parcel", "needs", "tracking"), {"statement_id": "held"}),
        (memory.long_term.add_entity, (scope, "parcel", "Object"), {}),
        (memory.reasoning.record_decision, (scope,), {"chosen": "reply"}),
        (memory.agents.create, (W, "B"), {"name": "Delivery"}),
        (memory.ontologies.create, (W, "tracking"), {"name": "Tracking", "source": "test",
                                                    "schema": '{"node_types":[{"label":"Parcel"}]}'}),
        (memory.verdicts.record, (scope,), {"value": "success"}),
        (memory.skills.publish, (W, sid), {"audience": "workspace"}),
        (memory.skills.unpublish, (W, sid), {}),
        (memory.review.release, (W, [fact.id]), {}),
        (memory.review.unmerge, (W, "missing"), {}),
        (memory.curation.promote, (W, []), {}),
        (memory.curation.remove, (W, []), {}),
        (memory.review.decide_many, (W,), {"min_similarity": .8, "decision": "reject"}),
        (memory.forget_memory, (scope, fact.identifier), {"reason": "legal"}),
        (memory.short_term.delete_message, (scope, "missing"), {}),
        (memory.forget, (scope,), {}),
        (memory.forget, (Scope("U"),), {}),
    ]
    for method, args, kwargs in calls:
        with pytest.raises(ValueError, match="by"):
            await method(*args, **kwargs, by=by)
    assert await dump(store) == before


async def checked(store, method, *args, **kwargs):
    """Use a valid payload for both calls, changing only the forged principal."""
    before = await dump(store)
    with pytest.raises(ValueError, match="by"):
        await method(*args, **kwargs, by="forged")
    assert await dump(store) == before, method.__name__
    return await method(*args, **kwargs)


async def stamp(store, item):
    [row] = await store.read("MATCH (n {identifier:$id, rev:$rev}) RETURN n.principalId AS actor, "
                             "n.principalKind AS kind, n.stage AS stage", {"id": item.identifier, "rev": item.rev})
    assert (row["actor"], row["kind"]) == ACTOR and row["stage"] == "explicit"


async def test_session_by_is_refused_for_every_explicit_write_and_forget(store, config):
    memory = await enabled(store, config)
    user = session(memory, "agent")
    a = await checked(store, user.long_term.add_entity, "parcel", "Object", description="Order")
    await stamp(store, a)
    b = await checked(store, user.long_term.add_entity, "package", "Object")
    member = session(memory, "member")
    merged = await checked(store, member.long_term.merge_duplicate_entities, b.id, a.id)
    await stamp(store, merged)
    fact = await checked(store, user.long_term.add_fact, "parcel", "has", "tracking")
    await stamp(store, fact)
    pref = await checked(store, user.long_term.add_preference, "support", "email")
    await stamp(store, pref)
    decision = await checked(store, user.reasoning.record_decision, chosen="follow up")
    await stamp(store, decision)
    updated = await checked(store, user.reasoning.set_decision_outcome, decision.id, "delivered")
    await stamp(store, updated)
    await checked(store, user.forget_memory, fact.identifier, reason="legal")
    [record] = await store.read("MATCH (t:Tombstone {identifier:$id}) RETURN t.forgottenBy AS actor, "
                                "t.forgottenByKind AS kind", {"id": fact.identifier})
    assert (record["actor"], record["kind"]) == ACTOR


async def test_session_by_is_refused_for_workbench_writes(store, config):
    memory = await enabled(store, config)
    member = session(memory, "member")
    await checked(store, member.agents.create, "A", name="Delivery", criteria=["Parcel located"])
    first = await member.agents.criteria("A")
    await checked(store, member.agents.update, "A", criteria=["Parcel located", "Customer informed"])
    second = await member.agents.criteria("A")
    assert first.revision != second.revision
    for record in (first, second):
        assert (record.created_by, record.created_by_kind) == ACTOR
    await memory.runs.start(Scope("U", "c", agent_id="A"))
    verdict = await checked(store, member.verdicts.record, value="success")
    assert (verdict.by, verdict.by_kind) == ACTOR
    schema = '{"node_types":[{"label":"Parcel"}]}'
    ontology = await checked(store, member.ontologies.create, "tracking", name="Tracking", source="test", schema=schema)
    revised = await checked(store, member.ontologies.revise, "tracking", schema)
    for record in (ontology.latest_revision, revised):
        assert (record.created_by, record.created_by_kind) == ACTOR
    sid = await draft(memory, "A")
    published = await checked(store, member.skills.publish, sid, audience="workspace")
    unpublished = await checked(store, member.skills.unpublish, sid)
    for record in (published, unpublished):
        assert (record.published_by, record.published_by_kind) == ACTOR


async def test_session_by_is_refused_for_all_review_decisions(store, config):
    memory = await enabled(store, config)
    scope = Scope("U", "c", agent_id="A")
    for index in range(2):
        a = await memory.long_term.add_entity(scope, f"shipment-{index}", "Object")
        b = await memory.long_term.add_entity(scope, f"package-{index}", "Object")
        await store.write(
            "MATCH (a:Entity {id:$a}), (b:Entity {id:$b}) "
            "CREATE (a)-[:SAME_AS {itemId:$item, status:'pending', confidence:0.9, createdAt:$now}]->(b)",
            {"a": a.id, "b": b.id, "now": memory._now(), "item": keys.review_item_id(a.id, b.id)},
        )
    review = session(memory, "member").review
    item, _ = await review.pending()
    result = await checked(store, review.decide, item.id, "confirm")
    assert (result.decided_by, result.decided_by_kind) == ACTOR
    [source] = await store.read("MATCH (e:Entity) WHERE e.mergedInto IS NOT NULL RETURN e.id AS id", {})
    await checked(store, review.unmerge, source["id"])
    assert await checked(store, review.decide_many, min_similarity=.8, decision="reject") == 1
    history = await review.history()
    assert len(history) == 2
    for record in history:
        assert record.status == "rejected" and (record.decided_by, record.decided_by_kind) == ACTOR
    fact = await memory.long_term.add_fact(scope, "parcel", "has", "tracking", level="agent")
    assert (await checked(store, review.release, [fact.id])).released == (fact.id,)
    [record] = await store.read("MATCH (s:Statement {id:$id}) RETURN s.releasedBy AS actor, "
                                "s.releasedByKind AS kind", {"id": fact.id})
    assert (record["actor"], record["kind"]) == ACTOR
