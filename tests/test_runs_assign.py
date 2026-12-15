"""Assignment is atomic and retains shared support."""
import pytest
from neo4j_agent_memory import Memory, Scope, NotFoundError, Principal, SessionContext
from neo4j_agent_memory.spaces import grants_user_agent, grants_workspace


async def test_assignment(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    for agent in ("a", "b"):
        await m.agents.create(w, agent, name=agent)
    for cid in ("one", "two"):
        await m.runs.start(Scope("u", cid, agent_id="a"))
    await m.runs.start(Scope("v", "three"))
    s = Scope("u", "one", agent_id="a")
    await m.long_term.add_fact(s, "Paris", "in", "France", statement_id="f", level="agent")
    await m.long_term.add_fact(s, "Lisbon", "in", "Portugal", statement_id="f2", level="agent")
    [msg] = await m.remember(Scope("u", "two", agent_id="a"), [{"role": "user", "content": "Lisbon"}])
    await store.write("MATCH (m:Message {id: $id}), (s:Statement {id: 'f2'}) CREATE (s)-[:EXTRACTED_FROM]->(m)", {"id": msg.id})
    with pytest.raises(NotFoundError):
        await m.runs.assign(w, ["one", "unknown"], "b")
    with pytest.raises(ValueError):
        await m.runs.assign(w, ["one"], "")
    assert (await m.runs.get(s)).agent_id == "a"
    [before] = await store.read("MATCH (s:Statement {id: 'f'}) RETURN s.rev AS rev", {})
    ctx = SessionContext("review", "", "", m.origin, Principal("owner", "human"), grants_workspace())
    assert await m.session(ctx).runs.assign(["one", "three"], agent_id="b") == 2
    assert len((await m.runs.list(w, agent_id="b")).items) == 2
    [moved] = await store.read("MATCH (s:Statement {id: 'f'}) RETURN properties(s) AS props", {})
    assert moved["props"]["space"] == "agent:b"
    assert moved["props"]["stage"] == "assign"
    assert moved["props"]["principalId"] == "owner"
    assert moved["props"]["parentRevs"] == [before["rev"]]
    assert await store.read(
        "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.space AS space, w.withdrawnBy AS actor", {}
    ) == [dict(id=moved["props"]["identifier"], rev=before["rev"], space="agent:a", actor="owner")]
    assert await store.read("MATCH (s:Statement {id: 'f2'}) RETURN s.agentId AS a", {}) == [{"a": "a"}]


@pytest.mark.parametrize("occupied", [False, True])
async def test_assignment_resolves_colliding_keys(store, config, occupied):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    await m.agents.create(w, "dest", name="Destination")
    for agent in ("a", "b"):
        s = Scope("u", agent, agent_id=agent)
        msg = await m.short_term.add_message(s, "user", "Portland")
        # Agent entities are a possible import. Ordinary W1 extraction writes them in org:.
        await store.write(
            "MATCH (m:Message {id: $id}) CREATE (e:Entity {id: $agent, key: $key, "
            "agentId: $agent, space: $space, name: 'Portland', aliases: [$alias]}) "
            "CREATE (m)-[:MENTIONS]->(e)",
            dict(id=msg.id, agent=agent, space="agent:" + agent, key=f"a:{agent}|city|portland", alias=agent + " town"),
        )
    await store.write(
        "MATCH (e:Entity {id: 'b'}) CREATE (e)-[:RELATED_TO {predicate: 'in'}]->"
        "(:Entity {id: 'state', space: 'org:', name: 'Oregon'})", {})
    if occupied:
        await store.write(
            "CREATE (:Entity {id:'target', agentId:'dest', name:'Portland', key:'a:dest|city|portland', "
            "space:'agent:dest'})", {})
    assert await m.runs.assign(w, ["b", "a"], "dest") == 2
    target = "target" if occupied else "a"
    [row] = await store.read(
        "MATCH (t:Entity {key:'a:dest|city|portland'})-[r:RELATED_TO {predicate:'in'}]->(:Entity {id:'state'}) "
        "RETURN t.id AS id, t.space AS space, t.aliases AS aliases, t.stage AS stage, r.space AS edge", {})
    assert row == {"id": target, "space": "agent:dest", "aliases": ["a town", "b town"],
                   "stage": "assign", "edge": "agent:dest"}
    assert await store.read(
        "MATCH (e:Entity {id:'b'})-[:RELATED_TO]->(:Entity {id:'state'}) "
        "RETURN e.mergedInto AS live, e.space AS space", {}) == [{"live": target, "space": "agent:b"}]
    # The workspace endpoint must not expose imported agent entities to either reader.
    for agent in ("b", "dest"):
        scope = Scope("u", "visit", agent_id=agent)
        ctx = SessionContext("visit", "u", agent, m.origin, Principal(agent, "agent"), grants_user_agent("u", agent))
        for reader, args in ((m, (scope,)), (m.session(ctx), ())):
            assert await reader.long_term.get_related_entities(*args, "state") == []


async def test_assignment_moves_a_skills_version_and_steps(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    await m.agents.create(w, "b", name="Destination")
    trace = await m.reasoning.start_trace(Scope("u", "one", agent_id="a"), "find")
    await store.write(
        "MATCH (t:ReasoningTrace {id:$id}) "
        "CREATE (s:Skill {id:'s', agentId:'a', space:'agent:a'})-[:HAS_VERSION]->"
        "(v:SkillVersion {id:'v', agentId:'a', space:'agent:a'})-[:DISTILLED_FROM]->(t) "
        "CREATE (v)-[:HAS_STEP]->(:SkillStep {id:'step', agentId:'a', space:'agent:a'}) "
        "CREATE (v)-[:HAS_COMPONENT]->(:SkillComponent {id:'p', agentId:'a', space:'agent:a'})", {"id": trace.id})
    await m.runs.assign(w, ["one"], "b")
    assert await store.read(
        "MATCH (n) WHERE n.id IN ['s', 'v', 'step', 'p'] RETURN n.agentId AS agent, n.space AS space, count(*) AS n",
        {}) == [{"agent": "b", "space": "agent:b", "n": 4}]


async def matching_runs(store, config, runs=(("u1", "a"), ("u2", "a"))):
    """Distil a fact and a decision for each run, with independent message evidence."""
    from test_write_extract import said
    from write_fakes import ScriptedLLM, item, items_reply

    cfg = config.with_values({"agents.enabled": True, "distill.enabled": True,
                              "distill.prompt": "distill-v3", "context.statements": True})
    reply = items_reply(
        item("fact", 1, "Delta is open", subject="Delta", predicate="is", object="open", about_speaker=False),
        item("decision", 1, "Build now", chosen="now", about_speaker=False),
    )
    memory = Memory(store, config=cfg, llm=ScriptedLLM(reply))
    await memory.setup()
    for agent in ("a", "b"):
        await memory.agents.create(Scope.workspace(), agent, name=agent)
    for i, (user, agent) in enumerate(runs, 1):
        await memory.remember(Scope(user, f"r{i}", agent_id=agent), said("Report", prefix=f"m{i}"))
    await memory.flush()
    return memory


async def test_assignment_binds_both_sides_until_local_corroboration(store, config, monkeypatch):
    from neo4j_agent_memory import VisibilityError
    from test_write_extract import said

    memory = await matching_runs(store, config)
    query = ("MATCH (s:Statement) RETURN s.conversationId AS run, s.id AS id, s.identifier AS identifier, "
             "s.space AS space, s.boundUserId AS owner, s.text AS text ORDER BY run, text")
    original = await store.read(query, {})
    assert len(original) == 4 and all(row["owner"] is None for row in original)
    left, moved = [row for row in original if row["text"] == "Delta is open"]

    def session(user, agent):
        return memory.session(SessionContext("visit", user, agent, memory.origin, Principal(agent, "agent"),
                                             grants_user_agent(user, agent)))

    with pytest.raises(VisibilityError):
        await session("u2", "a").runs.assign(["r2"], "b")
    with pytest.raises(VisibilityError):
        await memory.runs.assign(Scope("u2", agent_id="a"), ["r2"], "b")
    commits = []
    write = store.write_batch

    async def record(ops):
        await write(ops)
        commits.append(await store.read(query, {}))

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_batch", record)
        assert await memory.runs.assign(Scope.workspace(), ["r2"], "b") == 1

    async def check(user, agent, fact, permitted):
        scope = Scope(user, "visit", agent_id=agent)
        for reader, args in ((memory, (scope,)), (session(user, agent), ())):
            expected = {fact["id"]} if permitted else set()
            assert {h.id for h in (await reader.search("Delta", *args, kinds=["fact"])).hits} == expected
            assert {h.id for h in (await reader.long_term.search_facts(*args, "Delta")).hits} == expected
            context = await reader.context("Delta", *args)
            assert ("Delta is open" in context.text) == permitted
            assert (fact["id"] in context.sources) == permitted
            if permitted:
                assert (await reader.lookup(*args, fact["identifier"]))[0].item.id == fact["id"]
            else:
                with pytest.raises(NotFoundError):
                    await reader.lookup(*args, fact["identifier"])

    await check("u3", "b", moved, False)
    await check("u2", "b", moved, True)
    await check("u1", "a", left, True)
    await check("u2", "a", left, False)
    assert commits == [[dict(row, space="agent:b", owner="u2") if row["run"] == "r2"
                        else dict(row, owner="u1") for row in original]]
    await memory.remember(Scope("u3", "r3", agent_id="b"), said("Report", prefix="m3"))
    await memory.flush()
    assert {r["run"]: r["owner"] for r in await store.read(query, {})} == {"r1": "u1", "r2": None, "r3": None}
    assert (await session("u3", "b").lookup(moved["identifier"]))[0].item.id == moved["id"]


@pytest.mark.parametrize("runs, moving, expected", [
    ((("u1", "a"), ("u2", "a")), ["r1", "r2"], [None, None]),
    ((("u1", "a"), ("u2", "b")), ["r1"], [None, None]),
    ((("u1", "a"), ("u1", "b")), ["r1"], ["u1", "u1"]),
    ((("u1", "a"), ("u2", "a"), ("u3", "a")), ["r3"], [None, None, "u3"]),
])
async def test_assignment_counts_distinct_users_in_each_agent(store, config, runs, moving, expected):
    memory = await matching_runs(store, config, runs)
    await memory.runs.assign(Scope.workspace(), moving, "b")
    for label in ("Fact", "Decision"):
        rows = await store.read(f"MATCH (s:{label}) RETURN s.boundUserId AS user ORDER BY s.conversationId", {})
        assert [row["user"] for row in rows] == expected


async def test_release_only_applies_in_the_current_agent(store, config):
    memory = await matching_runs(store, config, ())
    w = Scope.workspace()
    scope = Scope("u2", "r2", agent_id="a")
    await memory.runs.start(scope)
    fact = await memory.long_term.add_fact(scope, "Delta", "is", "open", level="agent")
    assert (await memory.review.release(w, [fact.id])).released == (fact.id,)
    await memory.runs.assign(w, ["r2"], "b")
    other = Scope("u3", agent_id="b")
    with pytest.raises(NotFoundError):
        await memory.lookup(other, fact.identifier)
    assert (await memory.review.release(w, [fact.id])).released == (fact.id,)
    assert (await memory.lookup(other, fact.identifier))[0].item.id == fact.id


@pytest.mark.parametrize("second", ["u", "v"])
async def test_assignment_derives_summary_bindings_from_runs(store, config, second):
    from test_write_extract import said
    from test_write_summarize import model

    cfg = config.with_values({"agents.enabled": True, "summarize.enabled": True, "summarize.stretch_targets": 2,
                              "summarize.period_conversations": 2, "summarize.min_conversations": 2,
                              "summarize.levels": ["observation", "conversation", "period", "recurring"]})
    memory = Memory(store, config=cfg, llm=model())
    await memory.setup()
    await memory.agents.create(Scope.workspace(), "b", name="B")
    users = {f"c{i}": user for i, user in enumerate(("u", second, "u", second))}
    for cid, user in users.items():
        await memory.remember(Scope(user, cid, agent_id="a"),
                              said(*(f"Report {n}" for n in range(6)), prefix=cid))
    await memory.flush()
    # A stale binding must not override the actual support.
    await store.write("MATCH (r:Observation|Reflection) REMOVE r.userId", {})
    await memory.runs.assign(Scope.workspace(), list(users), "b")
    rows = await store.read("MATCH (r:Observation|Reflection) RETURN r.conversationId AS run, r.kind AS kind, "
                            "r.userId AS owner, r.space AS space", {})
    assert {r["kind"] for r in rows} == {None, "period", "recurring"}
    for row in rows:
        assert row["space"] == "agent:b"
        assert row["owner"] == users.get(row["run"], "u" if second == "u" else None)


async def test_assignment_keeps_draft_content_for_destination_reviewers(store, config):
    from support.skill_scenarios import draft_skill
    from test_curation_exit import reader

    memory, skill, traces = await draft_skill(store, config, agent="a", conversations=("r1", "r2"))
    w = Scope.workspace()
    await memory.agents.create(w, "b", name="B")
    await memory.runs.assign(w, ["r1", "r2"], "b")
    with pytest.raises(NotFoundError):
        await memory.skills.get(Scope.agent("a"), skill)
    draft = await memory.skills.get(w, skill)
    assert draft.space == "agent:b" and draft.status == "draft" and draft.name == "booking"
    assert set(draft.grounding) == set(traces)
    for user in ("u", "other"):
        scope = Scope(user, agent_id="b")
        for actor, args in ((memory, (scope,)), (reader(memory, user=user), ())):
            item = await actor.skills.get(*args, skill)
            assert item.status == "draft" and not item.name and not item.steps and not item.grounding
            assert not await actor.skills.recall(*args, "booking")
