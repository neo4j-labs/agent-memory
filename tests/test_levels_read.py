"""Read isolation, score merge order and fan-out under the same five shapes on both stores."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import axis
from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory.spaces import (
    grants_agent_wide, grants_org_read, grants_user, grants_user_agent, grants_workspace,
)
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
                    assert not levels.store.calls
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
    from neo4j_agent_memory import queries as Q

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
