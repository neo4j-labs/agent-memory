"""All optional context sections must use the same grants as the direct reads."""

import json

import pytest

from neo4j_agent_memory import Grant, Memory, Scope, VisibilityError
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user, grants_user_agent, grants_workspace
from neo4j_agent_memory.write.communities import write_partition
from protocol_doubles import UnitEmbedder
from support.skill_scenarios import finish, run, setup
from test_w1_isolation import A, ALL, ORG, TEAM, W, bind, matrix, seed
from write_fakes import ScriptedLLM

SECTIONS = {
    "guidance", "instructions", "traces", "statements", "timeline", "contradictions",
    "entities", "paths", "communities", "outline", "excerpts",
}


async def test_every_context_section_respects_scope_and_grants(store, config):
    cfg = config.with_values({
        "agents.enabled": True,
        "context.assemble": True, "context.guidance": True, "context.guidance_compose": True,
        "context.instructions": True, "context.traces": True, "context.statements": True,
        "context.timeline": True, "context.contradictions": True, "context.entities": True,
        "context.paths": True, "context.communities": True, "context.communities_route": "always",
        "context.outline": True, "context.outline_when": "always",
        "communities.summaries": True, "communities.summary_min_size": 2,
        "summarize.enabled": True, "summarize.stretch_targets": 2, "summarize.levels": ["observation"],
    })
    # Each summary inherits the visibility of the corresponding bound fact.
    # The unassigned run has no bound fact and only the workspace sees its summary.
    subjects = {"UA": "tokBoundUA", "VA": "tokBoundVA", "VB": "tokBoundVB", "UX": None}

    def summary(text):
        suffix = next(s for s in subjects if "tokMessage" + s in text)
        return json.dumps({"summary": "tokObservation" + suffix})

    llm = ScriptedLLM(by_format={
        "CommunitySummary": lambda _: '{"title":"Area","summary":"tokCommunity"}',
        "Summary": summary,
    })
    m = Memory(store, UnitEmbedder(), cfg, llm=llm)
    refs, _, _ = await seed(m)
    ua = Scope("U", "ua", agent_id="A")
    reply = await m.short_term.add_message(ua, "assistant", "tokReplyUA")
    followup = await m.short_term.add_message(ua, "user", "tokQuestionUA")
    [community_id] = await write_partition(m, "U", [[refs["tokWorkspace"].id, refs["tokRelated"].id]])
    assert (await m.flush()).complete
    # Model a team item with support from both users. Its evidence should
    # travel only to the source owner and to a workspace reader.
    await store.write(
        "MATCH (s:Statement {id:$fact}), (p:Statement {id:$pref}), (x:Statement {id:$other}), "
        "(u:Message {id:$u}), (v:Message {id:$v}) "
        "CREATE (s)-[:EXTRACTED_FROM]->(u), (s)-[:EXTRACTED_FROM]->(v), "
        "(s)-[:CONTRADICTS]->(p), (s)-[:CONTRADICTS]->(x)",
        {"fact": refs["tokTeamOne"].id, "pref": refs["tokTeamPrefOne"].id, "other": refs["tokTeamTwo"].id,
         "u": refs["tokMessageUA"].id, "v": refs["tokMessageVA"].id},
    )
    ids = {token: item.id for token, item in refs.items()}
    ids.update(tokCommunity=community_id, tokReplyUA=reply.id, tokQuestionUA=followup.id)
    observations = await store.read("MATCH (o:Observation) RETURN o.id AS id, o.content AS content", {})
    assert {row["content"] for row in observations} == {"tokObservation" + s for s in subjects}
    ids.update({row["content"]: row["id"] for row in observations})
    tokens = ALL | ids.keys()
    query = " ".join(sorted(tokens))

    def check(scope, allowed, result):
        permitted = allowed | ({"tokCommunity", "NEAR"} if ORG <= allowed else set())
        permitted.update("tokObservation" + s for s, item in subjects.items() if item in allowed or scope == W)
        if "tokMessageUA" in permitted:
            permitted.update(("tokReplyUA", "tokQuestionUA"))
        sections = {section.name: section for section in result.sections}
        text = str(result)
        seen = {t for t in tokens if t in text or (t in ids and ids[t] in text)}
        assert seen <= permitted, (scope, seen - permitted)
        assert set(result.sources) <= {ids[t] for t in permitted if t in ids}, scope
        if ORG <= allowed:
            assert "tokWorkspace NEAR tokRelated" in sections["paths"].text
            assert "tokCommunity" in sections["communities"].text
            assert set(sections["paths"].sources) == {ids[t] for t in ORG | {"NEAR"}}
            assert set(sections["communities"].sources) == {ids[t] for t in ORG | {"tokCommunity"}}
        else:
            assert sections.keys().isdisjoint({"entities", "paths", "communities"})
        if scope == W or scope == Scope("U", "ua", agent_id="A", team_id="T"):
            assert sections.keys() == SECTIONS, SECTIONS - sections.keys()
        for suffix, fact in subjects.items():
            if scope == W or fact in allowed:
                assert "tokObservation" + suffix in sections["outline"].text
        if "tokMessageUA" in permitted:
            assert "tokTraceUA" in sections["traces"].text
            assert "tokQuestionUA" in sections["timeline"].text
            assert "tokReplyUA" in sections["excerpts"].text
        if TEAM <= permitted:
            assert "tokTeamPrefOne" in sections["instructions"].text
            evidence = {ids[t] for t in ("tokMessageUA", "tokMessageVA") if t in permitted}
            [line] = [line for line in sections["statements"].lines if line.sources[0] == ids["tokTeamOne"]]
            assert set(line.sources[1:]) == evidence
            assert set(sections["contradictions"].sources) == evidence | {
                ids[t] for t in ("tokTeamOne", "tokTeamTwo", "tokTeamPrefOne") if t in permitted}
        return seen, set(result.sources), set(sections)

    for scope, grants, allowed in matrix(False):
        expected = check(scope, allowed, await m.context(query, scope))
        session = m.session(bind(m, scope, grants))
        assert check(scope, allowed, await session.context(query)) == expected
        if scope._wide == "agent":
            view = m.session(bind(m, scope, grants_agent_wide(scope.agent_id, "T"), "T"))
            check(scope, allowed | TEAM, await view.context(query))

    # The agent grant alone must not make the workspace graph readable.
    scope = Scope.agent("A")
    restricted = m.session(bind(m, scope, (Grant("agent:A", "read"),)))
    result = await restricted.context(query)
    check(scope, A, result)
    assert "tokFreeA" in result.text


async def published_skills(store, config):
    """A private skill for each agent, a workspace publication and a draft, all matching booking."""
    memory = await setup(store, config)
    ids = {}
    for agent in ("a", "b"):
        await memory.agents.create(W, agent, name=agent.upper())
        await run(memory, f"trip-{agent}", agent)
    for agent, name, audience in (("a", "private-a", "agent"), ("b", "private-b", "agent"),
                                  ("a", "everyone", "workspace"), ("a", "draft", None)):
        owner = Scope.agent(agent)
        ids[name] = await finish(memory, owner, await memory.skills.distill(owner, name=name))
        if audience:
            await memory.skills.publish(W, ids[name], audience=audience)
    return memory, ids


async def test_context_skills_follow_publication_and_grants(store, config):
    memory, ids = await published_skills(store, config)
    user = Scope("reader", "chat", agent_id="a")
    grants = grants_user_agent("reader", "a")
    assert (await memory.skills.get(W, ids["draft"])).name == "draft"

    async def check(scope, grants, names):
        direct = await memory.context("booking", scope, token_budget=500)
        session = memory.session(bind(memory, scope, grants))
        delegated = await session.context("booking", token_budget=500)
        assert direct.sections == delegated.sections
        assert direct.tokens == delegated.tokens <= 500
        lines = direct.section("skills").lines if names else ()
        assert {line.sources[0] for line in lines} == {ids[name] for name in names}
        assert {name for name in ids if name in direct.text} == set(names)
        if scope != W:
            assert all(len(line.sources) == 2 for line in lines)  # skill and version only
        if not names:
            assert not direct.sections

    await check(user, grants, ["private-a", "everyone"])
    await check(Scope.agent("a"), grants_agent_wide("a"), ["private-a", "everyone"])
    await check(Scope("reader"), grants_user("reader"), ["everyone"])
    await check(W, grants_workspace(), ["private-a", "private-b", "everyone"])
    restricted = memory.session(bind(memory, user, (Grant("user:reader", "read"),)))
    assert not (await restricted.context("booking")).sections
    with pytest.raises(VisibilityError):
        await memory.session(bind(memory, user, ())).context("booking")

    # Explicit opt-out leaves just the message legs, even with the application hint on.
    from test_context_sections import Recording, reader

    recording = Recording(store)
    off = reader(memory, {"context.skills": False, "procedures.recall": True}, recording)
    result = await off.context("booking", user)
    assert not result.sections and {leg.kind for leg in result.legs} == {"message"}
    assert not any("Skill" in q or ":Rule" in q or ":Decision" in q for q in recording.reads)

    await memory.skills.unpublish(W, ids["private-a"])
    await check(user, grants, ["everyone"])
    [version] = await store.read(
        "MATCH (s:Skill {id:$sid})-[:HAS_VERSION]->(v:SkillVersion) "
        "RETURN s.identifier AS identifier, v.rev AS rev", {"sid": ids["everyone"]})
    await memory.forget_memory(W, version["identifier"], rev=version["rev"], reason="user_request")
    await check(user, grants, [])
    await check(W, grants_workspace(), ["private-b"])
