"""Cross-level isolation through the program and session APIs, including negative controls."""

from __future__ import annotations

import pytest

from neo4j_agent_memory import (
    Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError, queries as Q,
)
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_team_writer, grants_user, grants_user_agent, grants_workspace,
)
from neo4j_agent_memory.tools import call_tool
from neo4j_agent_memory.write.graphrag_extract import schema_text
from protocol_doubles import UnitEmbedder
from support.recording import dump

W = Scope.workspace()
# Deliberately independent of readable(), grant expansion, and the Cypher predicates.
ORG = {"tokWorkspace", "tokRelated"}
TEAM = {"tokTeamOne", "tokTeamPrefOne"}
ALL_TEAMS = TEAM | {"tokTeamTwo"}
A = {"tokFreeA"}
B = {"tokFreeB"}
U_RUN = {"tokMessageUA", "tokTraceUA", "tokThoughtUA", "tokOutputUA", "tokTaskUA",
         "tokOutcomeUA", "tokSubjectUA", "tokKindUA", "tokVerdictUA", "tokMessageUX"}
V_RUN = {"tokMessageVA", "tokMessageVB"}
U = {"tokPersonalU"} | U_RUN
V = {"tokPersonalV"} | V_RUN
UA = {"tokBoundUA"}
VA = {"tokBoundVA"}
VB = {"tokBoundVB"}
ADMIN_A = {"tokAgentA", "tokCriterionA", "tokOntology"}
ADMIN_B = {"tokAgentB"}
WORKSPACE = (ORG | ALL_TEAMS | U_RUN | V_RUN | A | B | UA | VA | VB | ADMIN_A | ADMIN_B | {"tokSet"})
ALL = WORKSPACE | U | V
QUERY = " ".join(sorted(ALL))


def matrix(moved):
    # After UA moves to B and A is retired, A's remaining private data is workspace-only.
    yield Scope("U", "ua", agent_id="B"), grants_user_agent("U", "B"), U | B | ORG | (UA | A if moved else set())
    yield Scope("V", "vb", agent_id="B"), grants_user_agent("V", "B"), V | B | VB | ORG | (A if moved else set())
    yield Scope("U", "ua"), grants_user("U"), U | ORG
    yield Scope("V", "vb"), grants_user("V"), V | ORG
    yield Scope("U", "ua", team_id="T"), grants_user("U", "T"), U | ORG | TEAM
    yield Scope.agent("B"), grants_agent_wide("B"), B | ORG | ADMIN_B | (A if moved else set())
    yield Scope.agent(""), grants_agent_wide(""), ORG
    yield W, grants_workspace(), WORKSPACE
    yield Scope(""), grants_org_read(), ORG
    if not moved:
        yield Scope("U", "ua", agent_id="A"), grants_user_agent("U", "A"), U | A | UA | ORG | {"tokSet"}
        yield Scope("V", "va", agent_id="A"), grants_user_agent("V", "A"), V | A | VA | ORG | {"tokSet"}
        yield Scope("U", "ua", agent_id="A", team_id="T"), grants_user_agent("U", "A", "T"), (
            U | A | UA | ORG | TEAM | {"tokSet"})
        yield Scope.agent("A"), grants_agent_wide("A"), A | ORG | ADMIN_A | {"tokSet"}


def bind(m, scope, grants, team=None):
    return SessionContext(scope.conversation_id or "ua", scope.user_id, scope.agent_id or "", m.origin,
                          Principal("member", "human"), grants, team or scope.team_id)


async def seed(m):
    await m.setup()
    await m.agents.create(W, "A", name="tokAgentA", criteria=["tokCriterionA"])
    await m.agents.create(W, "B", name="tokAgentB")
    ontology = await m.ontologies.create(W, "travel", name="tokOntology", source="template", schema=schema_text("general"))
    await m.ontologies.assign(W, "A", ontology.latest_revision.id)
    refs = {}
    for user, agent, run in (("U", "A", "ua"), ("V", "A", "va"), ("V", "B", "vb"), ("U", None, "ux")):
        s = Scope(user, run, agent_id=agent)
        await m.runs.start(s, **({"kind": "tokKindUA", "task": "tokTaskUA", "subject": "tokSubjectUA"}
                                 if run == "ua" else {}))
        message = await m.short_term.add_message(s, "user", "tokMessage" + run.upper())
        refs["tokMessage" + run.upper()] = message
        if agent:
            bound = "tokBound" + run.upper()
            refs[bound] = await m.long_term.add_fact(s, "Guide", "mentions", bound, level="agent")
        if run in ("ua", "vb"):
            free = "tokFree" + agent
            refs[free] = await m.long_term.add_fact(s, "Region", "includes", free, level="agent")
            await m.review.release(W, [refs[free].id])
            token = "tokPersonal" + user
            refs[token] = await m.long_term.add_fact(s, "Guest", "likes", token)
        if run == "ua":
            tr = await m.reasoning.start_trace(s, "tokTraceUA")
            step = await m.reasoning.add_step(s, tr.id, thought="tokThoughtUA")
            call = await m.reasoning.record_tool_call(s, step.id, "search", {}, result="tokOutputUA")
            refs.update(tokTraceUA=tr, tokThoughtUA=step, tokOutputUA=call)
            await m.reasoning.complete_trace(s, tr.id, success=True)
            await m.runs.complete(s, success=True, outcome="tokOutcomeUA")
            await m.verdicts.record(W, conversation_id=run, value="success", rationale="tokVerdictUA")
    for team, text in (("T", "tokTeamOne"), ("T2", "tokTeamTwo")):
        s = Scope("U", "ua", agent_id="A", team_id=team)
        writer = m.session(bind(m, s, (*grants_user_agent("U", "A", team), *grants_team_writer(team))))
        refs[text] = await writer.long_term.add_fact("Team", "likes", text, level="team")
        if team == "T":
            refs["tokTeamPrefOne"] = await writer.long_term.add_preference("team", "tokTeamPrefOne", level="team")
    for name in ORG:
        refs[name] = await m.long_term.add_entity(Scope("U", "ua", agent_id="A"), name, "Place")
    refs["NEAR"] = await m.long_term.add_relationship(
        Scope("U", "ua", agent_id="A"), refs["tokWorkspace"].id, refs["tokRelated"].id, "NEAR")
    run_set = await m.run_sets.create(W, name="tokSet", agent_id="A", conversation_ids=["ua"])
    return refs, tr.id, run_set.id


async def exercise(m, scope, context, allowed, records, path):
    refs, trace_id, set_id = records
    target, args = (m.session(context), ()) if context else (m, (scope,))
    workspace = scope == W
    wide = scope._wide == "agent"
    content = workspace or bool(scope.user_id)
    agent = workspace or scope.agent_id is not None
    found = set()
    ids = {key: item.id for key, item in refs.items()}

    def collect(name, result):
        text = str(result)
        seen = {t for t in ALL if t in text or (t in ids and ids[t] in text)}
        assert not seen - allowed, (scope, bool(context), name, seen - allowed, text[:600])
        # An id can disclose an inaccessible source. It cannot by itself prove
        # that an allowed caller actually received the corresponding text.
        found.update(t for t in seen if t in text)

    async def check(name, call, visible=True):
        if visible:
            collect(name, await call)
        else:
            with pytest.raises(VisibilityError):
                await call

    for token, item in refs.items():
        if not getattr(item, "identifier", None):
            continue
        result = target.lookup(*args, item.identifier)
        if token in allowed:
            collect("lookup", await result)
        else:
            with pytest.raises(NotFoundError) as err:
                await result
            assert str(err.value) == f"no memory {item.identifier!r}"
    # A mixed search that includes user content needs permission for every kind.
    await check("search", target.search(QUERY, *args, k=30), content)
    for kind in ("message", "trace", "fact", "preference", "entity"):
        await check(kind, target.search(QUERY, *args, kinds=(kind,), k=30),
                    content or kind not in ("message", "trace"))
    await check("context", target.context(QUERY, *args))
    await check("recall_traces", target.recall_traces(QUERY, *args), content)
    await check("recall_procedures", target.recall_procedures(QUERY, *args))
    short, long, reasoning = target.short_term, target.long_term, target.reasoning
    if scope.conversation_id or context:
        await check("conversation", short.get_conversation(*args), content)
    await check("sessions", short.list_sessions(*args), content)
    await check("messages", short.search_messages(*args, QUERY), content)
    await check("traces", reasoning.list_traces(*args), content)
    await check("steps", reasoning.get_trace_with_steps(*args, trace_id), content)
    await check("stats", reasoning.get_tool_stats(*args), content)
    await check("similar", reasoning.get_similar_traces(*args, QUERY), content)
    await check("decisions", reasoning.get_precedents(*args, QUERY))
    await check("archived", target.retention.archived(*args), agent and content)
    for fn, value in ((long.get_entity, refs["tokWorkspace"].id), (long.get_entity_by_name, "tokWorkspace"),
                      (long.get_related_entities, refs["tokWorkspace"].id), (long.search_entities, QUERY),
                      (long.search_facts, QUERY), (long.search_preferences, QUERY)):
        await check("long_term", fn(*args, value))
    for tool, key in (("memory_search", "query"), ("memory_context", "question"), ("memory_recall_traces", "task")):
        call = call_tool(m, context or scope, tool, {key: QUERY})
        if scope._wide and not context:
            with pytest.raises(ValueError, match="wide"):
                await call
        else:
            collect(tool, await call)
    await check("counts", target.counts(*args), workspace)
    await check("agents", target.agents.list(*args, include_deleted=True), workspace)
    for name in ("A", "B"):
        can_read = workspace or (wide and scope.agent_id == name)
        await check("agent", target.agents.get(*args, name), can_read)
        await check("criteria", target.agents.criteria(*args, name), can_read)
    await check("ontologies", target.ontologies.list(*args), workspace or wide)
    if workspace or (wide and scope.agent_id == "A"):
        await check("ontology", target.ontologies.get(*args, "travel"))
        await check("revisions", target.ontologies.revisions(*args, "travel"))
    await check("runs", target.runs.list(*args), content or wide)
    kw = {"conversation_id": "ua"} if workspace or wide else {}
    for method in (target.runs.get, target.verdicts.list, target.verdicts.effective):
        await check("run detail", method(*args, **kw), content)
    if content or wide and scope.agent_id == "A":
        await check("state", target.verdicts.state(*args, **kw))
    for fn in (target.review.pending, target.review.history, target.review.counts):
        await check("review", fn(*args), workspace)
    for fn in (target.runs.stats, target.runs.markers, target.runs.tool_usage, target.runs.tool_gaps,
               target.runs.unmet_criteria, target.run_sets.list):
        await check("summary", fn(*args), agent)
    await check("daily", target.runs.daily(*args, 14, "UTC"), agent)
    await check("steps", target.runs.step_vocabulary(*args), content and agent)
    await check("observations", target.runs.observations(*args, classify=False), content and agent)
    await check("similar", target.runs.similar(*args, QUERY, agent_id=scope.agent_id or "A"), content and agent)
    if "tokSet" in allowed:
        await check("set", target.run_sets.get(*args, set_id))
        await check("compare", target.run_sets.compare(*args, set_id, set_id), scope.user_id != "V")
    await check("export", target.run_sets.export(*args, set_id, path), workspace or scope.user_id == "U")
    if workspace or scope.user_id == "U":
        collect("export", path.read_text())
        path.unlink()
    await check("skills", target.skills.list(*args))
    await check("recall", target.skills.recall(*args, QUERY))
    assert found == allowed, (scope, bool(context), allowed - found)
    return found


async def test_isolation(store, config, tmp_path):
    m = Memory(store, UnitEmbedder(), config.with_values({"agents.enabled": True}))
    records = await seed(m)
    for moved in (False, True):
        if moved:
            await m.runs.assign(W, ["ua"], agent_id="B")
            await m.agents.delete(W, "A")
        for scope, grants, allowed in matrix(moved):
            path = tmp_path / "runs.jsonl"
            seen = await exercise(m, scope, None, allowed, records, path)
            assert await exercise(m, scope, bind(m, scope, grants), allowed, records, path) == seen
            if scope._wide == "agent" and scope.agent_id:
                ctx = bind(m, scope, grants_agent_wide(scope.agent_id, "T"), team="T")
                await exercise(m, scope, ctx, allowed | TEAM, records, path)
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await m.session(bind(m, Scope("U", "ua", team_id="T"), grants_user("U"))).long_term.add_fact("a", "is", "b", level="team")
    assert await dump(store) == before


def agent_checks(store, monkeypatch):
    read = store.read
    checked = []

    async def track(statement, params):
        if statement == Q.RETIRED_AGENTS:
            checked.append(params["agentIds"])
        return await read(statement, params)

    monkeypatch.setattr(store, "read", track)
    return checked


async def test_exact_agent_spaces_follow_peer_retirement(store, config, monkeypatch):
    cfg = config.with_values({"agents.enabled": True, "context.statements": True})
    owner, peer = Memory(store, config=cfg), Memory(store, config=cfg)
    await owner.setup()
    await peer.setup()
    facts = {}
    for agent in ("A", "B"):
        await owner.agents.create(W, agent, name=agent)
        facts[agent] = await owner.long_term.add_fact(Scope("U", agent_id=agent), "Place", "has",
                                                      "tokPrivate" + agent, level="agent")
    scope = Scope("U", agent_id="A")
    mixed = peer.session(bind(peer, Scope("U"), (*grants_user("U"), Grant("agent:A", "read"),
                                               Grant("agent:B", "read"))))
    reviewer = peer.session(bind(peer, W, grants_workspace()))
    query = "tokPrivateA tokPrivateB"

    checked = agent_checks(store, monkeypatch)

    async def check(target, args, expected, exact=()):
        checked.clear()
        ids = {facts[a].id for a in expected}
        assert {h.id for h in (await target.search(query, *args, kinds=("fact",))).hits} == ids
        context = await target.context(query, *args)
        assert set(context.sources) == ids
        for agent, fact in facts.items():
            assert ("tokPrivate" + agent in context.text) == (agent in expected)
            if agent in expected:
                assert (await target.lookup(*args, fact.identifier))[0].item.id == fact.id
            else:
                with pytest.raises(NotFoundError):
                    await target.lookup(*args, fact.identifier)

        # Search, context (including annotations), then two lookups.
        assert checked == ([list(exact)] * 4 if exact else [])

    await check(peer, (scope,), "A", "A")
    await check(mixed, (), "AB", "AB")
    await owner.agents.delete(W, "A")
    await check(peer, (scope,), "", "A")
    await check(mixed, (), "B", "AB")
    only_a = peer.session(bind(peer, Scope("U"), (Grant("agent:A", "read"),)))
    with pytest.raises(VisibilityError):
        await only_a.search(query, kinds=("fact",))
    await check(peer.session(bind(peer, Scope("U"), grants_user("U"))), (), "")
    await check(peer, (W,), "AB")
    await check(reviewer, (), "AB")


async def test_run_sets_and_markers_follow_peer_retirement(store, config, monkeypatch):
    cfg = config.with_values({"agents.enabled": True})
    owner, peer = Memory(store, config=cfg), Memory(store, config=cfg)
    await owner.setup()
    await peer.setup()
    sets, markers = {}, {}
    for agent in ("A", "B"):
        record = await owner.agents.create(W, agent, name=agent)
        markers[agent] = await owner.runs.add_marker(W, "skill_published", "private" + agent, record.created_at,
                                                    agent_id=agent)
        await owner.runs.start(Scope("U", agent, agent_id=agent))
        sets[agent] = await owner.run_sets.create(W, name=agent, agent_id=agent, conversation_ids=[agent])
    a, b = sets["A"].id, sets["B"].id
    scope = Scope("U", agent_id="A")
    grants = (*grants_user("U"), Grant("agent:A", "read"))
    exact = peer.session(bind(peer, Scope("U"), grants))
    mixed = peer.session(bind(peer, Scope("U"), (*grants, Grant("agent:B", "read"))))
    reviewer = peer.session(bind(peer, W, grants_workspace()))
    checked = agent_checks(store, monkeypatch)
    for target, args in ((peer, (scope,)), (exact, ())):
        checked.clear()
        assert (await target.run_sets.compare(*args, a, a)).left.runs == 1
        assert await target.runs.markers(*args) == [markers["A"]]
        assert checked == [["A"]] * 2

    await owner.agents.delete(W, "A")
    for target, args in ((peer, (scope,)), (peer, (Scope.agent("A"),)), (exact, ())):
        checked.clear()
        for method, ids in (("list", ()), ("get", (a,)), ("compare", (a, a))):
            with pytest.raises(VisibilityError):
                await getattr(target.run_sets, method)(*args, *ids)
        with pytest.raises(VisibilityError):
            await target.runs.markers(*args)
        assert checked == [["A"]] * 4

    checked.clear()
    with pytest.raises(VisibilityError):
        await mixed.runs.markers(agent_id="A")
    assert await mixed.runs.markers(agent_id="B") == [markers["B"]]
    assert await mixed.run_sets.list() == [sets["B"]]
    with pytest.raises(NotFoundError):
        await mixed.run_sets.get(a)
    with pytest.raises(NotFoundError):
        await mixed.run_sets.compare(b, a)
    assert checked == [["A", "B"]] * 5
    with pytest.raises(VisibilityError):
        await mixed.run_sets.create(name="forbidden", agent_id="A", conversation_ids=[])

    checked.clear()
    for target, args in ((peer, (W,)), (reviewer, ())):
        assert await target.runs.markers(*args, agent_id="A") == [markers["A"]]
        assert {item.id for item in await target.run_sets.list(*args)} == {a, b}
        assert (await target.run_sets.get(*args, a)).held_elsewhere == 1
        assert (await target.run_sets.compare(*args, a, b)).left.runs == 1
    assert not checked


async def test_distill_refuses_retired_holder_on_peer(store, config):
    from support.skill_scenarios import setup

    owner = await setup(store, config)
    peer = Memory(store, config=owner.config, llm=owner.llm)
    await peer.setup()
    exact = peer.session(bind(peer, Scope("U"), grants_user_agent("U", "a")))
    denied = peer.session(bind(peer, Scope("U"), grants_user("U")))
    assert (await exact.skills.distill(agent_id="a")).stage == "selecting"
    await owner.agents.delete(W, "a")
    before = await dump(store)
    with pytest.raises(NotFoundError, match="no such agent"):
        await peer.skills.distill(Scope.agent("a"))
    with pytest.raises(NotFoundError, match="no such agent"):
        await exact.skills.distill(agent_id="a")
    with pytest.raises(VisibilityError):
        await denied.skills.distill(agent_id="a")
    assert await dump(store) == before
