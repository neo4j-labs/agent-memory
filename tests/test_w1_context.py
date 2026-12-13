"""All optional context sections must use the same grants as the direct reads."""

import json

from neo4j_agent_memory import Grant, Memory, Scope
from neo4j_agent_memory.spaces import grants_agent_wide
from neo4j_agent_memory.write.communities import write_partition
from protocol_doubles import UnitEmbedder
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
