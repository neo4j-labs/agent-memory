"""Space selection for write-stage results on both stores."""

import pytest

from neo4j_agent_memory import ConfigError, Memory, Scope
from test_write_extract import said
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply, rel


@pytest.mark.parametrize("extra", [{"distill.enabled": True}, {"extract.enabled": True, "extract.key_scope": "conversation"}])
async def test_incompatible_stage_settings(store, config, extra):
    cfg = config.with_values({"agents.enabled": True, **extra})
    memory = Memory(store, config=cfg, llm=ScriptedLLM(items_reply()))
    await memory.setup()
    with pytest.raises(ConfigError):
        await memory.flush()
    from neo4j_agent_memory import engine

    stage = "distill" if "distill.enabled" in extra else "extract"
    with pytest.raises(ConfigError):
        await engine.run_stage(memory, stage, Scope("u", "c"), ["m"])


async def test_domain_and_personal(store, config):
    cfg = config.with_values({"agents.enabled": True, "distill.enabled": True, "distill.prompt": "distill-v3"})
    reply = items_reply(
        item("fact", 1, "Delta is open", subject="Delta", predicate="is", object="open", about_speaker=False),
        item("decision", 1, "Build now", chosen="now", about_speaker=False),
        item("fact", 1, "My flight", subject="Ada", predicate="flies", object="Monday", about_speaker=True),
        item("fact", 1, "Flies", subject="user", predicate="flies", object="Monday", about_speaker=False),
        item("instruction", 1, "Remind me", about_speaker=False),
        item("preference", 1, "Aisle seat", about_speaker=False),
    )
    memory = Memory(store, config=cfg, llm=ScriptedLLM(reply))
    await memory.setup()
    for i, (user, agent) in enumerate((("u", "a"), ("v", "a"), ("v", "b"), ("u", None))):
        await memory.remember(Scope(user, f"r{i}", agent_id=agent), said("I like Delta and fly often.", prefix=f"m{i}"))
        await memory.flush()
        rows = await store.read("MATCH (s:Statement) RETURN s.space AS space, s.agentId AS agent, "
                                "s.text AS text, s.boundUserId AS bound, s.userId AS user, s.conversationId AS run", {})
        assert len(rows) == (i + 1) * 6
        for row in rows:
            if row["text"] in {"Build now", "Delta is open"}:
                assert row["user"] is None and row["space"] == "agent:" + row["agent"]
                if row["run"] == f"r{i}":
                    assert row["agent"] == (agent or "")
                assert row["bound"] == (None if row["agent"] == "a" and i else ("v" if row["run"] == "r2" else "u"))
            else:
                assert row["space"] == "user:" + row["user"] and row["agent"] is None


async def test_speaker_in_either_slot_stays_personal_despite_false_flag_and_repetition(store, config):
    cfg = config.with_values({"agents.enabled": True, "distill.enabled": True, "distill.prompt": "distill-v3"})
    reply = items_reply(
        item("fact", 1, "The user likes tea.", subject="the user", predicate="likes", object="tea",
             about_speaker=False),
        item("fact", 1, "Delta employs the user.", subject="Delta", predicate="employs", object="The  USER.",
             about_speaker=False),
        item("fact", 1, "The user guide covers tea.", subject="The user guide", predicate="covers", object="tea",
             about_speaker=False),
    )
    memory = Memory(store, config=cfg, llm=ScriptedLLM(reply))
    await memory.setup()
    for user in ("u", "v"):
        await memory.remember(Scope(user, f"r-{user}", agent_id="a"),
                              said("I like tea and work at Delta. The user guide covers tea.", prefix=user))
    await memory.flush()
    rows = await store.read("MATCH (s:Fact) RETURN s.space AS space, s.conversationId AS run, s.text AS text", {})
    assert len(rows) == 6
    for row in rows:
        expected = "agent:a" if row["text"].startswith("The user guide") else "user:" + row["run"][-1]
        assert row["space"] == expected
    hits = (await memory.search("tea Delta", Scope("w", agent_id="a"), kinds=["fact"])).hits
    assert {hit.item.text for hit in hits} == {"The user guide covers tea."}


async def test_shared_workspace_and_migrated_id(store, config):
    cfg = config.with_values({"agents.enabled": True, "extract.enabled": True})
    llm = ScriptedLLM(extract_reply([ent("Ada", description="An engineer"), ent("Jane")], [rel("Ada", "Jane", "KNOWS")]))
    memory = Memory(store, config=cfg, llm=llm)
    await memory.setup()
    await store.write_batch([("CREATE (:Entity {id:'old', key:'w:|person|ada', name:'Ada', type:'person', "
                              "normName:'ada', space:'org:'})", {})])
    for i in ("a", "b"):
        await memory.remember(Scope(i, "run" + i, agent_id=i), said("Ada knows Jane.", prefix=i))
        await memory.flush()
    assert await store.read("MATCH (e:Entity) RETURN e.space AS space, count(*) AS n", {}) == [{"space": "org:", "n": 2}]
    (row,) = await store.read("MATCH (e:Entity {id:'old'})-[r:KNOWS]->() RETURN r.sourceMessages AS messages", {})
    assert set(row["messages"]) == {"a1", "b1"}


async def test_reconciliation_within_one_space(store, config):
    from test_write_reconcile import fact, llm

    cfg = config.with_values({"agents.enabled": True, "distill.enabled": True, "distill.prompt": "distill-v3",
                              "reconcile.enabled": True})
    answer = {
        body: [{**fact(body, "Acme", "ships", "books", denial=deny), "about_speaker": personal}]
        for body, deny, personal in [("Acme ships books", False, False), ("Acme stopped", True, False),
                                     ("I work there", True, True)]
    }
    memory = Memory(store, config=cfg, llm=llm(answer))
    await memory.setup()
    for i, (agent, body) in enumerate([("a", "Acme ships books"), ("a", "I work there"),
                                       ("b", "Acme stopped"), ("a", "Acme stopped")]):
        await memory.remember(Scope("u", f"r{i}", agent_id=agent), said(body, prefix=f"m{i}"))
        await memory.flush()
    links = await store.read("MATCH (s:Statement)-[:CONTRADICTS|SUPERSEDED_BY]->(t:Statement) "
                             "RETURN s.space AS a, t.space AS b", {})
    assert links == [{"a": "agent:a", "b": "agent:a"}]


async def test_summaries_per_agent(store, config):
    from test_write_summarize import model

    cfg = config.with_values({"agents.enabled": True, "summarize.enabled": True, "summarize.stretch_targets": 2,
                              "summarize.period_conversations": 2, "summarize.min_conversations": 2,
                              "summarize.levels": ["observation", "conversation", "period", "recurring"]})
    memory = Memory(store, config=cfg, llm=model())
    await memory.setup()
    for i in range(4):
        scope = Scope("user" + str(i), f"r{i}", agent_id="a")
        await memory.remember(scope, said(*(f"Talk about report {n}" for n in range(6)), prefix=f"m{i}"))
    await memory.flush()
    rows = await store.read("MATCH (x:Observation|Reflection) RETURN x.space AS space, x.kind AS kind, "
                            "x.userId AS user, x.conversationId AS run, x.agentId AS agent", {})
    assert {r["kind"] for r in rows} >= {"period", "recurring"}
    assert all(r["space"] == "agent:a" and r["agent"] == "a" for r in rows)
    for row in rows:
        assert row["user"] == ("user" + row["run"][1:] if row["run"] else None)


async def test_analysis_scopes(store, config):
    from neo4j_agent_memory.write.communities import community_id, write_partition

    cfg = config.with_values({"agents.enabled": True, "salience.enabled": True})
    memory = Memory(store, config=cfg)
    await memory.setup()
    a = Scope("u", agent_id="a")
    x = await memory.long_term.add_entity(a, "Delta", "organization")
    y = await memory.long_term.add_entity(a, "Alba", "organization")
    await memory.long_term.add_relationship(a, x.id, y.id, "KNOWS")
    await memory.long_term.add_fact(a, "X", "is", "Y", level="agent", statement_id="xa")
    await memory.long_term.add_fact(Scope("u", agent_id="b"), "X", "is", "Z", level="agent", statement_id="xb")
    await store.write_batch([("MATCH (s:Statement {id:'xa'}), (e:Entity {id:$id}) CREATE (s)-[:ABOUT]->(e)", {"id": x.id})])
    assert await write_partition(memory, "u", [[x.id, y.id]]) == [community_id("org:", [x.id, y.id])]
    await memory.flush()
    assert await store.read("MATCH (c:Community) RETURN c.space AS space, c.userId AS user", {}) == [
        {"space": "org:", "user": None}]
    scores = await store.read("MATCH (s:Statement) RETURN s.id AS id, s.salience AS score ORDER BY id", {})
    assert scores == [{"id": "xa", "score": 1.0}, {"id": "xb", "score": 0.0}]
    ids = await store.read("MATCH (p:PipelineMeta) WHERE p.step='salience' RETURN p.id AS id", {})
    assert {r["id"] for r in ids} == {"analysis:salience:org:", "analysis:salience:agent:a", "analysis:salience:agent:b"}


async def test_replaying_extraction_preserves_keys_and_revisions(store, config):
    from neo4j_agent_memory import engine

    cfg = config.with_values({"agents.enabled": True, "extract.enabled": True, "agents.max_items_per_day": 1})
    memory = Memory(store, config=cfg, llm=ScriptedLLM(extract_reply([ent("Ada", description="An engineer")])))
    await memory.setup()
    scope = Scope("u", "r", agent_id="a")
    message, = await memory.remember(scope, said("Ada is an engineer."))
    await memory.flush()
    query = ("MATCH (e:Entity)<-[:CONTRIBUTES_TO]-(c:EntityContribution) "
             "RETURN properties(e) AS entity, properties(c) AS contribution")
    before = await store.read(query, {})
    await engine.run_stage(memory, "extract", scope, [message.id])
    assert await store.read(query, {}) == before


async def test_workspace_entity_paths(store, config):
    from test_write_extract import Embedder

    cfg = config.with_values({"agents.enabled": True, "path_embeddings.enabled": True,
                              "path_embeddings.method": "shortest"})
    memory = Memory(store, Embedder(), cfg)
    await memory.setup()
    a = Scope("u", agent_id="a")
    entities = [await memory.long_term.add_entity(a, name, "Person") for name in ("Alice", "Bob", "Casey")]
    for x, y in zip(entities, entities[1:]):
        await memory.long_term.add_relationship(a, x.id, y.id, "KNOWS")
    await memory.flush()
    rows = await store.read("MATCH (p:EntityPath) RETURN p.space AS space, p.userId AS user", {})
    assert rows and all(r["space"] == "org:" and r["user"] is None for r in rows)


def test_distill_v3_requires_boolean_speaker_flag():
    from pydantic import ValidationError

    from neo4j_agent_memory.write.distill import DistilledV3

    sample = item("preference", 1, "Give short answers.")
    for invalid in (sample, {**sample, "about_speaker": "true"}):
        with pytest.raises(ValidationError):
            DistilledV3.model_validate({"items": [invalid]})
