"""Read isolation, score merge order and fan-out under the same five shapes on both stores."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import axis
from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._levels import filters, variant
from neo4j_agent_memory._scope_filter import stage_space
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_user, grants_user_agent, grants_workspace, readable,
)
from support.query_catalog import sample_params
from support.recording import RecordingStore

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Two users, an unbound and two bound items in agent:a, another agent, Unassigned, a team and org.
ITEMS = (("u", "user:u", None), ("v", "user:v", None), ("au", "agent:a", "u"),
         ("av", "agent:a", "v"), ("a", "agent:a", None), ("b", "agent:b", None),
         ("none", "agent:", None), ("org", "org:", None), ("team", "team:t", None))


class Embedder:
    def embed_query(self, text):
        return axis(1)


def _session(memory, scope, grants):
    return memory.session(SessionContext(scope.conversation_id or "review", scope.user_id, scope.agent_id or "",
                                         memory.origin, Principal("tester", "human"), grants, scope.team_id))


@pytest.fixture
async def levels(store, config):
    memory = Memory(RecordingStore(store), Embedder(), config.with_values({"agents.enabled": True}))
    await memory.setup()
    for i, user in enumerate(("u", "v")):
        scope = Scope(user, f"c-{user}", agent_id="a")
        await memory.remember(scope, [{"id": "m-" + user, "role": "user", "content": f"Lisbon secret {user}",
                                       "created_at": T0 + timedelta(days=i)}])
        await store.write("CREATE (r:ReasoningTrace {id: $id, space: $space, userId: $user, task: 'Lisbon', "
                          "conversationId: $c, startedAt: $at, completedAt: $at, success: true, taskEmbedding: $vector})",
                          {"id": "r-" + user, "space": "user:" + user, "user": user, "c": f"c-{user}",
                           "at": T0 + timedelta(days=i), "vector": axis(1)})
    for label in ("Fact", "Preference", "Decision"):
        rows = [{"id": label + "-" + name, "identifier": label + "-" + name, "space": space, "boundUserId": bound,
                 "userId": name if name in ("u", "v") else None, "saidAt": T0 + timedelta(days=i),
                 "embedding": axis(1), "subject": "city", "predicate": "IS", "object": "Lisbon",
                 "text": "Lisbon " + name, "category": "travel", "preference": "Lisbon", "chosen": "Lisbon",
                 "conflictId": "two-heads" if name == "org" else None}
                for i, (name, space, bound) in enumerate(ITEMS)]
        await store.write(f"UNWIND $rows AS row CREATE (s:Statement:{label}) SET s += row", {"rows": rows})
    await store.write("UNWIND $rows AS row CREATE (e:Entity) SET e += row", {
        "rows": [{"id": "e-" + name, "space": key, "userId": name if name != "org" else None, "name": "Lisbon",
                  "createdAt": T0, "type": "City", "embedding": axis(1),
                  "identifier": "e-" + name, "key": key + "|city|lisbon"}
                 for name, key in (("u", "user:u"), ("v", "user:v"), ("org", "org:"))]})
    return memory


CASES = [
    (Scope("u", "c-u", agent_id="a"), grants_user_agent("u", "a"), ["u"], ["u", "au", "a", "org"], 3),
    (Scope("u", "c-u", agent_id="a", team_id="t"), grants_user_agent("u", "a", "t"),
     ["u"], ["u", "au", "a", "org", "team"], 4),
    (Scope("u", "c-u"), grants_user("u"), ["u"], ["u", "org"], 2),
    (Scope.agent("a"), grants_agent_wide("a"), [], ["a", "org"], 2),
    (Scope.agent(""), grants_agent_wide(""), [], ["none", "org"], 2),
    (Scope.workspace(), grants_workspace(), ["u", "v"], ["au", "av", "a", "b", "none", "org", "team"], 5),
    (Scope(""), grants_org_read(), [], ["org"], 1),
]


async def test_levels_and_cost(levels):
    for scope, grants, users, names, spaces in CASES:
        for target, args in ((levels, (scope,)), (_session(levels, scope, grants), ())):
            for kind, label, expected, count in (
                ("fact", "Fact", names, spaces), ("preference", "Preference", names, spaces),
                ("decision", "Decision", names, spaces), ("message", "m", users, len(users)),
                ("trace", "r", users, len(users)), ("entity", "e", ["org", "u"] if scope.user_id else ["org"],
                                                     2 if scope.user_id else 1),
            ):
                levels.store.calls.clear()
                if not expected:
                    with pytest.raises(VisibilityError):
                        await target.search("Lisbon", *args, kinds=(kind,))
                    status = [["read", Q.RETIRED_AGENTS, {"agentIds": ["a"]}]] if not args and scope.agent_id else []
                    assert levels.store.calls == status
                    continue
                if kind == "decision":
                    result = await target.reasoning.get_precedents(*args, "Lisbon", k=20)
                else:
                    result = await target.search("Lisbon", *args, kinds=(kind,), k=20)
                assert [h.id for h in result.hits] == [label + "-" + name for name in expected], (scope, kind)
                for hit in result.hits:
                    assert set(hit.legs) == {"vector", "fulltext"}, hit
                    assert hit.conflict_id == ("two-heads" if label in ("Fact", "Preference", "Decision")
                                               and hit.id.endswith("-org") else None)
                queries = [q for op, q, _ in levels.store.calls if op == "read"]
                assert sum(q.count(" IN (VECTOR INDEX ") for q in queries) == count
                assert sum(q.count(" IN (FULLTEXT INDEX ") for q in queries) == 1


async def test_missing_grant_and_unreadable_item(levels):
    scope = Scope("u", "c-u", agent_id="a", team_id="t")
    session = _session(levels, scope, (Grant("agent:a", "read"),))
    assert [h.id for h in (await session.search("Lisbon", kinds=("fact",))).hits] == ["Fact-a"]
    with pytest.raises(VisibilityError):
        await session.long_term.get_entity("e-org")
    with pytest.raises(NotFoundError):
        await levels.long_term.get_entity(scope, "e-v")
    assert await levels.reasoning.get_trace_with_steps(scope, "r-v") is None
    assert [r.id for r in await levels.reasoning.list_traces(Scope.workspace())] == ["r-v", "r-u"]
    assert [s.id for s in await levels.short_term.list_sessions(scope)] == ["c-u"]
    with pytest.raises(VisibilityError):
        await levels.recall_traces("Lisbon", Scope.agent("a"))


async def test_context_and_recall_cannot_follow_a_hidden_source(levels):
    store = levels.store.inner
    await store.write("MATCH (s:Statement {id: 'Fact-org'}), (d:Statement {id: 'Decision-org'}), "
                      "(p:Statement {id: 'Decision-v'}), (m:Message {id: 'm-v'}) "
                      "CREATE (d)-[:HAS_PRECEDENT]->(p), (s)-[:EXTRACTED_FROM]->(m), (d)-[:GROUNDED_IN]->(m)", {})
    links = await _guarded(levels, Q.RECALL_STATEMENT_LINKS, ids=["Decision-org"], types=["HAS_PRECEDENT", "GROUNDED_IN"])
    assert links == []
    cfg = levels.config.with_values({"context.statements": True, "context.statements_max": 20})
    memory = Memory(levels.store, Embedder(), cfg)
    for scope in (Scope("u", agent_id="a"), Scope.agent("a"), Scope("")):
        decisions = await levels.reasoning.get_precedents(scope, "Lisbon", k=20)
        assert all(not hit.item.precedent_ids for hit in decisions.hits)
        context = await memory.context("Lisbon", scope)
        assert "Fact-org" in context.section("statements").sources
        for ctx in (context, await levels.context("Lisbon", scope), await levels.recall_procedures("Lisbon", scope, k=20)):
            assert "secret v" not in ctx.text
            ids = {source for section in ctx.sections for line in section.lines for source in line.sources}
            assert ids.isdisjoint({"m-v", "Decision-v", "Fact-v"})
    visible_context = await memory.context("Lisbon", Scope("v"))
    assert any(line.sources == ("Fact-org", "m-v") for line in visible_context.section("statements").lines)
    visible = await levels.reasoning.get_precedents(Scope("v"), "Lisbon")
    assert any(hit.item.precedent_ids == ("Decision-v",) for hit in visible.hits)


async def test_pending_user_hidden_including_workspace_and_bound_grants(levels):
    await levels.store.inner.write(Q.FORGET_JOB_START, {"jobId": "forget:v"})
    hidden = await levels.search("Lisbon", Scope("v", agent_id="a"))
    assert not hidden.hits and all(leg.status == "skipped" for leg in hidden.legs)
    for target, args in ((levels, (Scope.workspace(),)), (_session(levels, Scope.workspace(), grants_workspace()), ())):
        result = await target.search("Lisbon", *args, kinds=("fact", "message", "trace"), k=20)
        assert {hit.id for hit in result.hits} == {
            "m-u", "r-u", "Fact-a", "Fact-au", "Fact-b", "Fact-none", "Fact-team", "Fact-org",
        }


async def test_full_and_partial_run_grants_do_not_widen_statement_reads(levels):
    scope = Scope("u", "c-u", agent_id="a")
    session = _session(levels, scope, (Grant("user:*", "read", "runs"),))
    assert {hit.id for hit in (await session.search("Lisbon", kinds=("message",))).hits} == {"m-u", "m-v"}
    with pytest.raises(VisibilityError):
        await session.search("Lisbon", kinds=("fact",))
    session = _session(levels, scope, (Grant("user:*", "read", "numbers"),))
    with pytest.raises(VisibilityError):
        await session.search("Lisbon", kinds=("trace",))


async def test_skill_sources_and_unpublished_skills(levels):
    store = levels.store.inner
    await store.write(
        "MATCH (r:ReasoningTrace {id: 'r-v'}) "
        "CREATE (s:Skill {id:'published', name:'Lisbon', description:'Visit Lisbon', embedding:$vector, "
        "status:'published', publishedVersionId:'ver', space:'agent:a'})-[:HAS_VERSION]->"
        "(v:SkillVersion {id:'ver', space:'agent:a'})-[:DISTILLED_FROM]->(r) "
        "CREATE (v)-[:HAS_STEP]->(t:SkillStep {id:'step', space:'agent:a', position:1, name:'Look up flights'}) "
        "CREATE (:Skill {id:'draft', name:'Lisbon', status:'draft', space:'agent:a', embedding:$vector})",
        {"vector": axis(1)},
    )
    for scope in (Scope("u", agent_id="a"), Scope.agent("a"), Scope.workspace(), Scope("u")):
        ctx = await levels.recall_procedures("Lisbon", scope, k=20)
        ids = {source for section in ctx.sections for line in section.lines for source in line.sources}
        assert ("published" in ids) == (scope != Scope("u"))
        assert ("r-v" in ids) == (scope == Scope.workspace())
        assert "draft" not in ids


async def test_agent_bound_outline_and_source_visibility(levels):
    params = {"rows": [{"id": "o-" + name, "space": space, "userId": user, "content": "Lisbon " + name,
                        "sourceMsgIds": ["m-u", "m-v"], "embedding": axis(1)}
                       for name, space, user in ITEMS if space.startswith("agent:")]}
    await levels.store.inner.write(
        "MATCH (c:Conversation {id:'c-u'}) UNWIND $rows AS row "
        "CREATE (c)-[:HAS_OBSERVATION]->(o:Observation) SET o += row", params)
    memory = Memory(levels.store, Embedder(), levels.config.with_values({
        "context.outline": True, "context.outline_when": "always",
    }))
    for scope, expected, sources, count in (
        (Scope("u", agent_id="a"), {"o-a", "o-au"}, {"m-u"}, 1),
        (Scope.agent("a"), {"o-a"}, set(), 1),
        (Scope("u"), set(), set(), 0),
        (Scope.workspace(), {"o-a", "o-au", "o-av", "o-b", "o-none"}, {"m-u", "m-v"}, 3),
    ):
        levels.store.calls.clear()
        ctx = await memory.context("Lisbon", scope)
        ids = {source for section in ctx.sections if section.name == "outline"
               for line in section.lines for source in line.sources}
        assert ids == expected | sources
        assert sum(q.count("VECTOR INDEX idx_observation_embedding") for _, q, _ in levels.store.calls) == count


async def test_salience_ranks_only_readable_statements_even_without_an_end_user(levels):
    cfg = levels.config.with_values({
        "context.fusion": "rrf", "context.salience": True, "context.statements": True,
        "context.statements_max": 30, "context.statements_depth": 30,
    })
    memory = Memory(levels.store, Embedder(), cfg)
    await memory.setup()
    await memory.store.write("MATCH (n:Statement) SET n.salience = 1.0", {})
    for scope, grants, _, names, _ in CASES:
        direct = await memory.context("Lisbon", scope)
        bound = await _session(memory, scope, grants).context("Lisbon")
        for result in (direct, bound):
            [report] = [r for r in result.legs if r.leg == "salience" and r.kind == "statement"]
            assert report.status == "ran", (scope, report)
            ids = set(result.section("statements").sources)
            assert {i for i in ids if i.startswith("Fact-")} == {"Fact-" + name for name in names}
            assert report.hits == len(ids), (scope, report, ids)


async def _guarded(levels, query, **values):
    """Run the same variant as a user-agent read. Include only parameters used by the text."""

    scope = Scope("u", "c-u", agent_id="a")
    f = filters(readable(scope), set(), scope.conversation_id)
    text = variant(f, query)
    params = sample_params("guard", text, {"userId": "u", **f.params, **values})
    return await levels.store.inner.read(text, params)


async def test_summary_and_retention_follow_the_observation_space(levels):
    await levels.store.inner.write(
        "MATCH (c:Conversation {id:'c-u'}) UNWIND ['a','b'] AS agent "
        "CREATE (c)-[:HAS_OBSERVATION]->(o:Observation {id:'o'+agent, space:'agent:'+agent, userId:'u', retention:'archived'}) "
        "CREATE (r:Reflection {id:'r'+agent, space:'agent:'+agent, userId:'u'})-[:GROUNDED_IN]->(o)", {})
    for query in (Q.SUMMARY_NODES_USER, Q.SUMMARY_NODES_SHARED, Q.RETENTION_OF_OBSERVATIONS, Q.RETENTION_LIST["Observation"]):
        rows = await _guarded(levels, query, ids=["oa", "ob"], states=["archived"])
        assert [row["id"] for row in rows] == ["oa"], query
    rows = await _guarded(levels, Q.OUTLINE_USER_SUMMARIES)
    assert [row["id"] for row in rows] == ["ra"]
    await levels.store.inner.write(
        "CREATE (:Message {id:'other-run', space:'user:u', conversationId:'other', retention:'archived'}), "
        "(:Message {id:'hidden', space:'user:v', conversationId:'c-u', retention:'archived'})", {})
    assert await _guarded(levels, Q.RETENTION_LIST["Message"], states=["archived"]) == []


async def test_conversation_children_and_judgements_check_space(levels):
    await levels.store.inner.write(
        "MATCH (c:Conversation {id:'c-u'}), (d:Conversation {id:'c-v'}), (m:Message {id:'m-v'}) "
        "SET c.judgedVerdict='ok', d.judgedVerdict='hidden', m.createdAt=$earlier "
        "CREATE (c)-[:HAS_MESSAGE]->(m)", {"earlier": T0 - timedelta(days=1)})
    for query in (Q.CONVERSATION_GET, Q.CONVERSATIONS_LIST):
        assert [r["messageCount"] for r in await _guarded(levels, query)] == [1]
    for query in (Q.CONVERSATION_MESSAGES, Q.CONVERSATION_RECENT_MESSAGES):
        assert [r["id"] for r in await _guarded(levels, query)] == ["m-u"]
    assert [r["startedAt"] for r in await _guarded(levels, Q.CONVERSATION_STARTS)] == [T0]
    rows = await _guarded(levels, Q.CONVERSATION_JUDGEMENTS, ids=["c-u", "c-v"])
    assert [r["id"] for r in rows] == ["c-u"]


async def test_trace_and_skill_traversals_guard_each_step_and_call(levels):
    await levels.store.inner.write(
        "MATCH (rt:ReasoningTrace {id:'r-u'}), (other:ReasoningTrace {id:'r-v'}) "
        "CREATE (rt)-[:HAS_STEP]->(a:AgentStep {id:'a',space:'user:u',traceId:'r-u'}) "
        "CREATE (rt)-[:HAS_STEP]->(b:AgentStep {id:'b',space:'user:v',traceId:'r-v'}) "
        "CREATE (a)-[:USED_TOOL]->(tc:ToolCall {id:'tc',space:'user:v',toolName:'hidden'}) "
        "CREATE (b)-[:USED_TOOL]->(tc) "
        "CREATE (v:SkillVersion {id:'ver'})-[:HAS_STEP]->(st:SkillStep {id:'st'}) "
        "CREATE (v)-[:DISTILLED_FROM]->(rt), (v)-[:DISTILLED_FROM]->(other), "
        "(st)-[:GROUNDED_IN]->(a), (st)-[:GROUNDED_IN]->(b), (st)-[:GROUNDED_IN]->(tc) "
        "CREATE (:ReasoningTrace {id:'other', space:'user:u', conversationId:'other', task:'Lisbon', completedAt:$now})",
        {"now": T0})
    for query in (Q.TRACE_STEPS, Q.TRACES_STEPS):
        rows = await _guarded(levels, query, traceId="r-u", ids=["r-u"])
        assert [r["id"] for r in rows] == ["a"]
        assert rows[0]["toolCalls"] == []
    assert await _guarded(levels, Q.TOOL_STATS) == []
    members = await _guarded(levels, Q.RECALL_SKILL_MEMBERS, versionIds=["ver"])
    assert [r["traceId"] for r in members] == ["r-u"]
    steps = await _guarded(levels, Q.RECALL_SKILL_STEPS, versionIds=["ver"])
    assert set(steps[0]["groundedTraces"]) == {"r-u"}
    page = await _guarded(levels, Q.TRACE_FULLTEXT_PAGED, text="Lisbon")
    assert [r["id"] for r in page[0]["rows"]] == ["r-u"]


async def test_hidden_successors_do_not_replace_or_suppress_visible_results(levels):
    await levels.store.inner.write(
        "MATCH (old:Statement {id:'Fact-org'}), (current:Statement {id:'Fact-u'}), (hidden:Statement {id:'Fact-v'}) "
        "SET hidden.saidAt=$earlier CREATE (old)-[:SUPERSEDED_BY {closed:true}]->(current), "
        "(old)-[:SUPERSEDED_BY {closed:true}]->(hidden), (current)-[:SUPERSEDED_BY {closed:true}]->(hidden)",
        {"earlier": T0 - timedelta(days=1)})
    rows = await _guarded(levels, Q.STATEMENT_SUPERSESSION, ids=["Fact-org"])
    assert [r["id"] for r in rows] == ["Fact-u"]
    assert rows[0]["replacedOn"] == T0


async def test_entity_joins_check_source_alias_target_and_counts(levels):
    await levels.store.inner.write(
        "MATCH (m:Message), (s:Statement:Fact), (e:Entity {id:'e-org'}), "
        "(alias:Entity {id:'e-u'}), (hidden:Entity {id:'e-v'}) "
        "WHERE m.userId=s.userId AND m.userId IN ['u','v'] "
        "SET alias.mergedInto=hidden.id, hidden.betweenness=100.0, e.betweenness=1.0 "
        "CREATE (m)-[:MENTIONS]->(e), (s)-[:ABOUT]->(e), (m)-[:MENTIONS]->(alias), (s)-[:ABOUT]->(alias), "
        "(m)-[:MENTIONS]->(hidden), (s)-[:ABOUT]->(hidden)", {})
    for prefix, entities, bridges in (("m-", Q.MESSAGE_ENTITIES, Q.BRIDGE_OF_MESSAGES),
                                     ("Fact-", Q.STATEMENT_ENTITIES, Q.BRIDGE_OF_STATEMENTS)):
        ids = [prefix + "u", prefix + "v"]
        rows = await _guarded(levels, entities, ids=ids, messageIds=ids)
        assert rows == [{"sourceId": ids[0], "entityId": "e-org"}]
        rows = await _guarded(levels, bridges, ids=ids)
        assert rows == [{"id": ids[0], "value": 1.0}]
    for query in (Q.ENTITY_LINK_COUNTS_USER, Q.ENTITY_LINK_COUNTS_SHARED):
        rows = await _guarded(levels, query, entityIds=["e-org"])
        assert rows == [{"entityId": "e-org", "messages": 1, "statements": 1}]


async def test_agent_writes_and_stages_check_the_right_owner(levels):
    store = levels.store.inner
    await store.write(
        "MATCH (c:Conversation {id:'c-u'}), (m:Message {id:'m-v'}), (s:Statement {id:'Fact-u'}) "
        "CREATE (c)-[:HAS_OBSERVATION]->(:Observation {id:'foreign', space:'agent:b'}), "
        "(s)-[:EXTRACTED_FROM]->(m)", {})
    summaries = await store.read(Q.AGENT_SUMMARIES, {"agentId": "a", "space": "agent:a"})
    assert summaries == []
    assert await store.read(Q.RECONCILE_SPACE_MESSAGES, {"messageIds": ["m-v"], "userId": "u"}) == []
    text = stage_space(Q.RECONCILE_STATEMENTS, statements=True)
    rows = await store.read(text, {"ids": ["Fact-a", "Fact-b"], "userId": "agent:a"})
    assert [r["id"] for r in rows] == ["Fact-a"]
    text = stage_space(Q.COMMUNITY_GRAPH_ENTITIES)
    assert [r["id"] for r in await store.read(text, {"userId": "org:"})] == ["e-org"]
    params = sample_params("guard", Q.MESSAGES_WRITE_AGENT, {
        "ids": ["attempt"], "messages": [{"id": "attempt", "offset": 0, "createProps": {}, "props": {}}],
        "conversationId": "c-u", "userId": "u", "agentId": "b",
    })
    await store.write(Q.MESSAGES_WRITE_AGENT, params)
    assert await store.read("MATCH (m:Message {id:'attempt'}) RETURN m.id AS id", {}) == []


async def test_projection_and_pagerank_guard_both_ends(levels):
    """Execute the portable graph selection on both engines, replacing only the GDS procedure."""

    store = levels.store.inner
    await store.write(
        "MATCH (s:Statement {id:'Fact-a'}), (visible:Entity {id:'e-org'}), (hidden:Entity {id:'e-v'}), "
        "(other:Statement {id:'Fact-v'}) "
        "SET hidden.userId='u', other.userId='u' "
        "CREATE (s)-[:ABOUT]->(hidden), (s)-[:ABOUT]->(visible), (s)-[:CONTRADICTS]->(other) "
        "CREATE (:Entity {id:'agent-alias', space:'agent:a', mergedInto:'e-org'})", {})
    f = filters(readable(Scope("u", agent_id="a")), set(), None)

    async def read(text):
        return await store.read(text, sample_params("guard", text, {
            "userId": "u", "seedIds": ["e-org", "e-v"], **f.params,
        }))

    projection = variant(f, Q.GdsGraph.PROJECT_USER_GRAPH).partition("RETURN gds.graph.project")[0]
    rows = await read(projection + "RETURN s.id AS source, t.id AS target")
    assert {"Fact-v", "e-v"}.isdisjoint(r["source"] for r in rows)
    assert {r["target"] for r in rows if r["source"] == "Fact-a"} == {"e-org"}
    pagerank = variant(f, Q.GdsGraph.PAGERANK_STREAM)
    seeds = pagerank.partition("WITH collect(e)")[0]
    assert await read(seeds + "RETURN e.id AS id") == [{"id": "e-org"}]
    results = pagerank.partition("WITH gds.util.asNode(nodeId) AS n, score ")[2]
    rows = await read("MATCH (n:Statement) WITH n, 1 AS score " + results)
    assert "Fact-a" in {r["id"] for r in rows} and "Fact-v" not in {r["id"] for r in rows}

    for agent in (False, True):
        query = stage_space(Q.GdsGraph.PROJECT_USER_ANALYSIS, statements=agent)
        selection = query.partition("RETURN gds.graph.project")[0]
        rows = await store.read(selection + "RETURN s.id AS source, t.id AS target", {
            "userId": "agent:a" if agent else "org:", "types": ["ABOUT", "CONTRADICTS"],
        })
        expected = {f"{label}-{key}" for label in ("Fact", "Decision", "Preference") for key in ("a", "au", "av")}
        assert {r["source"] for r in rows} == (expected if agent else {"e-org"})
        assert {r["target"] for r in rows if r["target"]} == ({"e-org"} if agent else set())


async def test_shared_recency_uses_only_readable_messages(levels):
    await levels.store.inner.write(
        "CREATE (:Message {id:'hidden', space:'user:v', createdAt:$later})", {"later": T0 + timedelta(days=2)})
    assert await _guarded(levels, Q.RECENCY_REFERENCE_SHARED) == [{"reference": T0}]
