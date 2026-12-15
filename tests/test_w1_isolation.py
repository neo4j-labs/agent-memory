"""Cross-level isolation through the program and session APIs, including negative controls."""

from __future__ import annotations

import pytest

from neo4j_agent_memory import (
    Grant, Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError, queries as Q,
)
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_team_writer, grants_user, grants_user_agent, grants_workspace,
)
from neo4j_agent_memory.tools import call_tool
from neo4j_agent_memory.write.graphrag_extract import schema_text
from protocol_doubles import UnitEmbedder
from support.recording import RecordingStore, dump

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
    assert not (await peer.flush(Scope.agent("a"))).stages
    with pytest.raises(NotFoundError, match="no such agent"):
        await peer.skills.distill(Scope.agent("a"))
    with pytest.raises(NotFoundError, match="no such agent"):
        await exact.skills.distill(agent_id="a")
    with pytest.raises(VisibilityError):
        await denied.skills.distill(agent_id="a")
    assert await dump(store) == before


def identifier_calls(caller, refs, trace, run_set, entity):
    """Use the same ids before and after a wipe, including in errors that echo the input."""
    m, args = caller(Scope("V", "ua", agent_id="B"), grants_user_agent("V", "B"))
    wide, wide_args = caller(Scope.agent("B"), grants_agent_wide("B"))
    workspace, workspace_args = caller(W, grants_workspace())
    personal = refs["tokPersonalU"]
    yield "runs.get", m.runs.get(*args)
    yield "verdicts.list", m.verdicts.list(*args)
    yield "verdicts.effective", m.verdicts.effective(*args)
    yield "verdicts.record", m.verdicts.record(*args, value="success")
    yield "verdicts.request_judge", m.verdicts.request_judge(*args)
    yield "verdicts.state", wide.verdicts.state(*wide_args, conversation_id="ua")
    yield "run_sets.get", wide.run_sets.get(*wide_args, run_set)
    yield "agents.get", wide.agents.get(*wide_args, "A")
    yield "lookup", m.lookup(*args, personal.identifier)
    yield "forget_memory", m.forget_memory(*args, personal.identifier, reason="error")
    yield "get_entity", m.long_term.get_entity(*args, entity.id)
    yield "get_trace_with_steps", m.reasoning.get_trace_with_steps(*args, trace)
    yield "delete_message", m.short_term.delete_message(*args, refs["tokMessageUA"].id)
    for name in ("promote", "demote", "remove"):
        yield "curation." + name, getattr(workspace.curation, name)(*workspace_args, [personal.id], reason="error")


@pytest.mark.parametrize("session", [False, True], ids=["scope", "session"])
async def test_unreadable_identifiers_match_absent(store, config, session):
    # Entities written before enabling agents remain personal.
    legacy = Memory(store, config=config)
    await legacy.setup()
    entity = await legacy.long_term.add_entity(Scope("U"), "Private", "Place")
    settings = config.with_values({"agents.enabled": True, "curation.enabled": True})
    m = Memory(RecordingStore(store), UnitEmbedder(), settings)
    records = await seed(m)

    def caller(scope, grants):
        return (m.session(bind(m, scope, grants)), ()) if session else (m, (scope,))

    async def answers():
        before = await dump(store)
        m.store.calls.clear()
        result = {}
        for name, call in identifier_calls(caller, *records, entity):
            try:
                result[name] = await call
            except (NotFoundError, VisibilityError) as error:
                result[name] = (type(error), str(error))
        assert all(call[0] == "read" for call in m.store.calls)
        assert await dump(store) == before
        return result

    # A readable message still requires the run's agent.
    other, args = caller(Scope("U", "ua", agent_id="B"), grants_user_agent("U", "B"))
    with pytest.raises(ScopeError, match="another agent"):
        await other.short_term.delete_message(*args, records[0]["tokMessageUA"].id)

    hidden = await answers()
    await m.wipe(W, keep_workbench=False)
    assert hidden == await answers()
    for name in ("list", "effective", "record", "request_judge", "state"):
        assert hidden["verdicts." + name] == (NotFoundError, "run not found")
    assert hidden["get_trace_with_steps"] is None
    assert hidden["delete_message"] is False
    for name in ("promote", "demote", "remove"):
        assert hidden["curation." + name] == (NotFoundError, "unknown memory id")


@pytest.mark.parametrize("session", [False, True], ids=["scope", "session"])
async def test_caller_chosen_ids_are_global(store, config, session):
    m = Memory(RecordingStore(store), config=config.with_values({"agents.enabled": True}))
    await m.setup()

    def caller(user, conversation):
        scope = Scope(user, conversation)
        return (m.session(bind(m, scope, grants_user(user))), ()) if session else (m, (scope,))

    # Supply a free id, then attempt the same write as another user.
    def writes(user):
        message = {"role": "user", "content": "hello"}
        target, args = caller(user, "single-run")
        yield target.short_term.add_message(*args, **message)
        target, args = caller(user, "batch-run")
        yield target.short_term.add_messages(*args, [message])
        target, args = caller(user, "remember-run")
        yield target.remember(*args, [message])
        target, args = caller(user, "trace-run")
        yield target.reasoning.start_trace(*args, "task")
        target, args = caller(user, user)
        yield target.short_term.add_message(*args, "user", "hello", message_id="single")
        batch = [dict(message, id=user + "-fresh"), dict(message, id="batch")]
        yield target.short_term.add_messages(*args, batch)
        yield target.remember(*args, [dict(message, id="remember")])
        yield target.long_term.add_fact(*args, "a", "likes", "b", statement_id="fact")
        yield target.long_term.add_preference(*args, "seat", "aisle", statement_id="preference")
        yield target.reasoning.record_decision(*args, chosen="a", decision_id="decision")
        yield target.reasoning.start_trace(*args, "task", trace_id="trace")
        yield target.reasoning.add_step(*args, user + "-trace", action="plan", step_id="step")
        yield target.reasoning.record_tool_call(*args, user + "-step", "calendar", {}, tool_call_id="call")

    for user in ("U", "V"):
        scope = Scope(user, user)
        await m.reasoning.start_trace(scope, "task", trace_id=user + "-trace")
        await m.reasoning.add_step(scope, user + "-trace", action="plan", step_id=user + "-step")
    for call in writes("U"):
        await call
    before = await dump(store)
    m.store.calls.clear()
    for call in writes("V"):
        with pytest.raises(ScopeError) as exc:
            await call
        assert type(exc.value) is ScopeError
    assert all(call[0] == "read" for call in m.store.calls)
    assert await dump(store) == before
