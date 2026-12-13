"""Exercise the local processing variants on both stores, including every bound scope shape."""

from neo4j_agent_memory import _local_stages, queries as Q, setup
from neo4j_agent_memory._scope_filter import ScopedStatement
from support.query_catalog import QUERY_NAMES, SAMPLES, sample_params
from support.recording import dump
from test_query_conformance import FORBIDDEN
from test_query_plans import shapes


def _variants(table):
    names = {getattr(Q, name): name for name in QUERY_NAMES}
    assert table
    for original, query in table.items():
        name = names[original]
        assert query != original, name
        assert isinstance(query, ScopedStatement) == isinstance(original, ScopedStatement), name
        broken = [rule for rule, pattern in FORBIDDEN.items() if pattern.search(query)]
        assert not broken, (name, broken)
        for shape, scope in shapes(query, name).items():
            # Use the conformance fixture's own ids in the exact shapes.
            overrides = {key: None for key, value in scope.items() if value is None}
            if name == "LEARN_TRACES_JUDGED_USER":
                overrides["userId"] = SAMPLES["userId"]
            if name == "CONVERSATION_JUDGEMENTS":
                overrides["ids"] = SAMPLES["conversationIds"]
            yield name, shape, query, sample_params(name, query, overrides)


async def _seed(store, config):
    await setup(store, config)
    for name in ("MESSAGES_WRITE_AGENT", "TRACE_WRITE_AGENT", "STEP_WRITE", "TOOL_CALL_WRITE"):
        query = getattr(Q, name)
        await store.write(query, sample_params(name, query))
    await store.write(
        "MATCH (c:Conversation)-[:HAS_TRACE]->(t:ReasoningTrace) "
        "SET t.completedAt=$now, c.judgeRequestedAt=$now, c.judgedVerdict='success', c.judgedLastMessageId='m9'",
        {"now": SAMPLES["now"]})


async def test_local_stage_reads_ignore_quarantine(store, config):
    await _seed(store, config)
    variants = list(_variants(_local_stages.READS))
    # In a clean cache, guarding the query must not hide valid rows.
    expected = {(name, shape): await store.read(getattr(Q, name), params)
                for name, shape, _, params in variants}
    assert expected["PENDING_MESSAGES", "as written"]
    assert expected["OUTCOME_TRACE_STEPS", "as written"]
    for name in ("LEARN_TRACES_USER", "LEARN_TRACES_JUDGED_USER"):
        assert expected[name, "as written"][0]["steps"] == 1
    await store.write(
        "MATCH (c:Conversation)-[:HAS_TRACE]->(t:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id:'m1', space:'quarantine:', userId:c.userId, "
        "conversationId:c.id, role:'user', content:'private', index:0, createdAt:$now}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id:'unindexed', space:'quarantine:', userId:c.userId, "
        "conversationId:c.id, role:'system', content:'private'}) "
        "CREATE (c)-[:HAS_TRACE]->(:ReasoningTrace {id:'hidden', space:'quarantine:', userId:c.userId, "
        "conversationId:c.id, task:'private', completedAt:$now}) "
        "CREATE (t)-[:HAS_STEP]->(:AgentStep {id:'hidden', space:'quarantine:', reasoning:'private'}) "
        "CREATE (s)-[:USED_TOOL]->(:ToolCall {id:'hidden', space:'quarantine:', toolName:'private'}) "
        "CREATE (:Conversation {id:'hidden', space:'quarantine:', userId:c.userId, judgedVerdict:'success', "
        "judgeRequestedAt:$now})", {"now": SAMPLES["now"]})
    actual = {(name, shape): await store.read(query, params) for name, shape, query, params in variants}
    assert actual == expected


async def test_local_stage_writes_preserve_pulled_and_explicit_records(store, config):
    await _seed(store, config)
    for name in ("ENTITIES_EXTRACT_WRITE", "FACTS_WRITE", "DECISIONS_WRITE", "OBSERVATION_WRITE",
                 "REFLECTION_WRITE", "USER_REFLECTION_WRITE", "USER_REFLECTION_GROUNDED_IN_OBSERVATIONS"):
        query = getattr(Q, name)
        await store.write(query, sample_params(name, query))
    await store.write(
        "MATCH (s:Statement), (m:Message {id:'m9'}) SET s.text='keep' CREATE (s)-[:EXTRACTED_FROM]->(m)", {})
    variants = list(_variants(_local_stages.WRITES))
    for state in ("pulled", "local"):
        await store.write("MATCH (n) WHERE NOT n:PipelineMeta SET n.syncState=$state", {"state": state})
        before = await dump(store)
        for _, _, query, params in variants:
            await store.write(query, params)
        assert await dump(store) == before, state

    # The same stage must still be able to update and prune its own results.
    await store.write("MATCH (n) WHERE NOT n:PipelineMeta SET n.syncState='derived'", {})
    for name, _, query, params in variants:
        if name in ("FACTS_WRITE", "OBSERVATIONS_DELETE"):
            await store.write(query, params)
    assert await store.read("MATCH (s:Statement {id:'st-1'}) RETURN s.text AS text", {}) == [
        {"text": SAMPLES["statements"][0]["props"]["text"]}
    ]
    assert not await store.read("MATCH (o:Observation {id:'o-1'}) RETURN o.id AS id", {})
