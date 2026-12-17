"""Import discipline: which module loads which engine or model package, on both backends. Every
script runs in a fresh interpreter and prints what it loaded."""

from __future__ import annotations

import json
import subprocess
import sys

from support.missing_target import missing_target as missing_target

SCRIPT = r"""
import asyncio, json, sys, tempfile, os

import neo4j_agent_memory
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope, setup, migrate
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_embeddings, sanitise_fulltext
from neo4j_agent_memory.stores import RelateStore


async def main():
    config = MemoryConfig(embedding=EmbeddingConfig(dimensions=4))
    store = RelateStore(os.path.join(tempfile.mkdtemp(), "imports.rl"))
    try:
        await setup(store, config)
        await migrate(store, config)
        rows = [{"id": "m1", "props": {"userId": "u1", "conversationId": "c1", "content": "budget note", "embedding": [1.0, 0.0, 0.0, 0.0]}}]
        check_embeddings({"rows": rows}, 4)
        await store.write("UNWIND $rows AS row MERGE (m:Message {id: row.id}) SET m += row.props", {"rows": rows})
        scope = Scope("u1")
        found = await store.read(Q.MESSAGE_VECTOR_SEARCH_USER, {**scope.params(), "embedding": [1.0, 0.0, 0.0, 0.0], "k": 1, "fetch": 10})
        (text,) = await store.read(Q.MESSAGE_FULLTEXT_PAGED, {**scope.params(), "text": sanitise_fulltext("Budget?"), "k": 1, "fetch": 10})
        assert [r["id"] for r in found] == ["m1"] and [r["id"] for r in text["rows"]] == ["m1"]
    finally:
        await store.close()

    # The same through the Memory API, with no embedder and no LLM.
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "memory.rl")), config=config)
    try:
        assert "neo4j_agent_memory.namespaces.review" not in sys.modules
        for name in ("agents", "runs", "verdicts", "run_sets", "skills", "ontologies"):
            try:
                getattr(memory, name)
            except neo4j_agent_memory.ConfigError:
                pass
            else:
                raise AssertionError(f"{name} should be unavailable with agents disabled")
            assert "neo4j_agent_memory.namespaces." + name not in sys.modules
        assert "neo4j_agent_memory.namespaces.aggregates" not in sys.modules
        assert "neo4j_agent_memory.write.skills" not in sys.modules
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        await memory.remember(scope, [{"role": "user", "content": "budget note"}])
        entity = await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION")
        other = await memory.long_term.add_entity(scope, "Rome", "LOCATION")
        await memory.long_term.add_relationship(scope, entity.id, other.id, "LOCATED_IN")
        await memory.long_term.add_fact(scope, "Acme", "LOCATED_IN", "Rome")
        trace = await memory.reasoning.start_trace(scope, "budget")
        step = await memory.reasoning.add_step(scope, trace.id, thought="think")
        await memory.reasoning.record_tool_call(scope, step.id, "calc", {})
        result = await memory.search("budget", scope, kinds=["message", "fact", "entity", "trace"])
        assert {h.kind for h in result.hits} == {"message", "trace"}, result
        assert {(l.kind, l.leg) for l in result.skipped()} == {
            ("message", "vector"), ("fact", "vector"), ("entity", "vector"), ("trace", "vector"),
        }
        # The context with no embedder: the fulltext leg alone.
        assert (await memory.context("budget", Scope("u1"))).sources
        # The sections over statements and entities, and the entity leg, read nothing of the write path.
        sections = config.with_values({"context.assemble": True, "context.instructions": True, "context.statements": True,
                                       "context.entities": True, "context.entity_leg": True})
        assert (await Memory(memory.store, config=sections).context("Acme budget", Scope("u1"))).sources
        # flush() with every write stage off: an empty result, and nothing of the write path imported.
        assert await memory.flush() == neo4j_agent_memory.FlushResult((), 0, 0)
        # Procedural memory with learn off (rows 9, 17, 18): recall on an empty store, and learn() doing nothing.
        assert (await memory.recall_procedures("budget", Scope("u1"))).sections == ()
        assert await memory.learn(Scope("u1")) == neo4j_agent_memory.FlushResult((), 0, 0)
        traced = config.with_values({"context.traces": True})
        assert (await Memory(memory.store, config=traced).context("budget", Scope("u1"))).sources
        # ADR 0098 (hardening track): a recorded decision and its precedents, with no embedder.
        decision = await memory.reasoning.record_decision(scope, chosen="the budget plan", entities=[entity.id], trace_id=trace.id)
        assert [h.id for h in (await memory.reasoning.get_precedents(scope, "budget plan")).hits] == [decision.id]
        # The read side's hardening values on (entities_superseded at "show"): no more is imported.
        hardened = sections.with_values({"context.anchor_names": True, "context.instructions_complete": True})
        assert (await Memory(memory.store, config=hardened).context("Acme budget", Scope("u1"))).sources
        # The review of 2026-11-27: room kept for the Excerpts, and concurrent writes on one Memory.
        roomy = sections.with_values({"context.excerpts_share": 0.3})
        assert (await Memory(memory.store, config=roomy).context("Acme budget", Scope("u1"))).sources
        await asyncio.gather(*(memory.remember(Scope("u1", conversation_id="c9"), [{"role": "user", "content": f"n {i}"}])
                               for i in range(3)))
        # forget() sends its complete lists whatever the switches say (ADR 0100): constants only.
        await memory.forget(Scope("u1", conversation_id="c1"))
        await memory.forget(Scope("u1"))
    finally:
        await memory.close()

    # With a duck-typed embedder: the vector legs run, with and without the model-call wrapper.
    from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller

    class Embedder:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0] if "budget" in text else [0.0, 1.0, 0.0, 0.0]

    model_config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4))
    for calls in (None, ModelCaller(MemoryCache())):
        memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "vectors.rl")), embedder=Embedder(), config=model_config, calls=calls)
        try:
            await memory.setup()
            scope = Scope("u1", conversation_id="c1")
            await memory.remember(scope, [{"role": "user", "content": "budget note"}])
            await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION", description="budget owner")
            result = await memory.search("budget", scope, kinds=["message", "entity", "trace"])
            assert {(h.kind, l) for h in result.hits for l in h.legs} >= {("message", "vector"), ("entity", "vector")}, result
            assert not [l for l in result.legs if l.leg == "vector" and l.status != "ran"], result
            # Memory.context(), at the defaults and with every context candidate switched on.
            assert (await memory.context("budget", Scope("u1"))).sources
            for disagreement, compose in ((True, False), (False, False), (True, True)):  # the note, and composed
                every = model_config.with_values({"context.assemble": True, "context.fusion": "rrf", "context.token_budget": 2000,
                                                  "context.timeline": True, "context.session_labels": True, "context.guidance": True,
                                                  "context.guidance_disagreement": disagreement,
                                                  "context.guidance_compose": compose,
                                                  "context.instructions": True, "context.statements": True,
                                                  "context.entities": True, "context.entity_leg": True,
                                                  "context.traces": True})
                assembled = await Memory(memory.store, embedder=Embedder(), config=every, calls=calls).context("budget", Scope("u1"))
                assert {s.name for s in assembled.sections} >= {"guidance"} and assembled.sources, assembled
        finally:
            await memory.close()

    # migrate() on a store shaped the way NAMS provisions it.
    from neo4j_agent_memory.schema import v1

    store = await RelateStore.open(os.path.join(tempfile.mkdtemp(), "nams.rl"))
    try:
        for statement in v1.nams_statements(4):
            await store.write(statement, {})
        await store.write("CREATE (:Conversation {id: 'c', userId: ''})-[:HAS_MESSAGE]->(:Message {id: 'm', content: 'x', embedding: [1.0, 0.0, 0.0, 0.0]})", {})
        assert (await migrate(store, config)).version == 2
    finally:
        await store.close()

    # Before the compliance kit, which loads pydantic itself.
    EARLY["write"] = sorted(m for m in sys.modules if m == "neo4j_agent_memory.write" or m.startswith("neo4j_agent_memory.write."))
    EARLY["pydantic"] = "pydantic" in sys.modules
    for optional in ("httpx", "starlette", "uvicorn", "neo4j_agent_memory.nams", "neo4j_agent_memory.reference_server"):
        assert optional not in sys.modules, optional
    # Queue rows 5 and 6: with their values at the defaults, neither read side is loaded.
    EARLY["read_side"] = sorted(m for m in ("neo4j_agent_memory.supersession", "neo4j_agent_memory.summaries")
                                if m in sys.modules)
    # Rows 14, 6, 15 and 8 are off: nothing of them is loaded.
    EARLY["graph"] = sorted(m for m in ("neo4j_agent_memory.write.communities", "neo4j_agent_memory.analytics",
                                        "neo4j_agent_memory.graph_legs") if m in sys.modules)

    # The compliance kit's adapter over the same path.
    from neo4j_agent_memory.tck_adapter import MemoryAdapter

    adapter = MemoryAdapter(Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "tck.rl")), config=config))
    try:
        await adapter.setup()
        await adapter.add_message("s1", "user", "budget note")
        assert len(await adapter.search_messages("budget", threshold=0.0)) == 1
    finally:
        await adapter.teardown()


EARLY = {}
asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
print(json.dumps({"loaded": loaded, **EARLY}))
"""

# A write stage running on embedded Relate, with a plain scripted LLM and a duck-typed
# embedder: the runner and the probe stage load pydantic and nothing heavy.
STAGE_SCRIPT = r"""
import asyncio, json, os, re, sys, tempfile

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller
from neo4j_agent_memory.stores import RelateStore


class Reply:
    def __init__(self, content):
        self.content = content
        self.usage = None


class ScriptedLLM:
    model_name = "scripted"
    model_params = {}
    supports_structured_output = True

    async def ainvoke(self, input, response_format=None, **kwargs):
        text = input if isinstance(input, str) else input[-1]["content"]
        numbers = re.findall(r"^\[(\d+)\] TARGET", text, re.M)
        if response_format is None:  # neo4j-graphrag's extractor, in text mode
            return Reply(json.dumps({"nodes": [{"id": "0", "label": "Person", "properties": {"name": "user"}},
                                               {"id": "1", "label": "Object", "properties": {"name": "budget note"}}],
                                     "relationships": [{"type": "OWNS", "start_node_id": "0", "end_node_id": "1",
                                                        "properties": {}}]}))
        if response_format.__name__ == "Extracted":
            return Reply(json.dumps({"entities": [{"name": "budget note", "type": "object", "description": None},
                                                  {"name": "note budget", "type": "object", "description": None}],
                                     "relations": []}))
        if response_format.__name__ == "Learned":
            call = re.search(r"^Call (\S+): (\S+) status", text, re.M)
            return Reply(json.dumps({"skill": {"name": "use-calc", "description": "Use the calculator.", "intent": "sum",
                                               "topics": ["sums"], "components": [],
                                               "steps": [{"name": "sum", "description": "Add it up.", "why": None,
                                                          "tool": call.group(2), "done_when": None, "sources": [call.group(1)]}]},
                                     "rules": [], "decisions": []}))
        if response_format.__name__ == "Distilled":
            said = re.findall(r"^\[(\d+)\] TARGET \S+ \(\w+\) \w+: (.*)$", text, re.M)
            return Reply(json.dumps({"items": [
                {"kind": "fact", "message": int(n), "text": f"The user has a {body}.", "subject": "the user",
                 "predicate": "has", "object": body, "denial": False, "event_date": None, "category": None,
                 "chosen": None, "alternatives": [], "reason": None} for n, body in said]}))
        if response_format.__name__ == "Reconciled":
            pairs = re.findall(r"^\[(\d+)\] EARLIER", text, re.M)
            return Reply(json.dumps({"decisions": [{"pair": int(n), "relation": "supersedes", "confidence": 0.9,
                                                    "reason": "scripted"} for n in pairs]}))
        if response_format.__name__ == "Summary":
            return Reply(json.dumps({"summary": "A summary of the budget."}))
        return Reply(json.dumps({"notes": [{"target": int(n), "note": "a note"} for n in numbers]}))


class Embedder:
    def embed_query(self, text):
        return [1.0, 0.0, 0.0, 0.0]


async def main():
    from neo4j_agent_memory.write import runner
    from neo4j_agent_memory.write.probe import ProbeStage

    config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4))
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "stage.rl")), Embedder(), config,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget note"}])
        result = await runner.flush(memory, [ProbeStage()])
        assert result.complete and result.stage("probe").written == {"notes": 1}, result
        assert await memory.flush() == runner.FlushResult((), 0, 0)
    finally:
        await memory.close()

    # Statement distillation, switched on, through Memory.flush().
    distill = config.with_values({"distill.enabled": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "distill.rl")), Embedder(), distill,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget note"}])
        result = await memory.flush()
        assert result.complete and result.stage("distill").written == {"facts": 1}, result
    finally:
        await memory.close()
    # The same with distill-v2 (E9 of 2026-11-28): a prompt constant, nothing more loaded.
    v2 = distill.with_values({"distill.prompt": "distill-v2"})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "distill2.rl")), Embedder(), v2,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget note"}])
        result = await memory.flush()
        assert result.complete and result.stage("distill").written == {"facts": 1}, result
    finally:
        await memory.close()
    assert "neo4j_agent_memory.write.distill" in sys.modules  # the check below can see the stage
    # A stage that is switched off loads nothing of its own.
    off = [m for m in ("neo4j_agent_memory.write.extract", "neo4j_agent_memory.write.resolve",
                       "neo4j_agent_memory.write.graphrag_extract") if m in sys.modules]
    assert off == [], off

    # Extraction with no schema and resolution, switched on, through Memory.flush().
    both = config.with_values({"extract.enabled": True, "resolve.enabled": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "extract.rl")), Embedder(), both,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget note and note budget"}])
        result = await memory.flush()
        assert result.complete and result.stage("extract").written["entities_created"] == 2, result
        assert result.stage("resolve").written.get("merges") == 1, result
    finally:
        await memory.close()
    assert "neo4j_agent_memory.write.resolve" in sys.modules and "neo4j_agent_memory.write.graphrag_extract" not in sys.modules
    # Row 24's values are off: nothing of it is loaded.
    assert "neo4j_agent_memory.write.properties" not in sys.modules

    # Row 24's resolution switched on (no schema, so no unique property): it loads
    # write.properties and nothing of neo4j-graphrag.
    scored = both.with_values({"resolve.properties": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "properties.rl")), Embedder(), scored,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget note and note budget"}])
        result = await memory.flush()
        assert result.complete and result.stage("resolve").written.get("merges") == 1, result
    finally:
        await memory.close()
    assert "neo4j_agent_memory.write.properties" in sys.modules
    rows = ("neo4j_agent_memory.write.reconcile", "neo4j_agent_memory.write.summarize", "neo4j_agent_memory.supersession",
            "neo4j_agent_memory.summaries", "neo4j_agent_memory.write.reconcile_knn")
    assert [m for m in rows if m in sys.modules] == []  # rows 5 and 6 off: nothing of theirs

    # Queue rows 5 and 6 switched on, every read value with them, over Relate.
    both = config.with_values({
        "distill.enabled": True, "reconcile.enabled": True, "summarize.enabled": True, "context.statements": True,
        "context.instructions": True, "context.statements_superseded": "mark", "context.instructions_superseded": "hide",
        "context.contradictions": True, "context.outline": True, "context.outline_when": "always",
        "context.outline_leg": True, "search.exclude_superseded": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "rows56.rl")), Embedder(), both,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget of 5000"},
                                                                  {"role": "user", "content": "budget of 6200"}])
        result = await memory.flush()
        assert result.complete and result.stage("reconcile").written.get("superseded_by") == 1, result
        assert result.stage("summarize").written.get("observations") == 1, result
        assert (await memory.context("budget", Scope("u1"))).sources
        await memory.search("budget", Scope("u1"), kinds=["fact"])
        await memory.forget(Scope("u1", conversation_id="c1"))
    finally:
        await memory.close()
    assert [m for m in rows[:4] if m not in sys.modules] == [] and rows[4] not in sys.modules

    # G1 on Relate: a ConfigError naming Graph Data Science, and nothing of the GDS client.
    from neo4j_agent_memory import ConfigError

    knn = both.with_values({"reconcile.candidates": "knn"})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "knn.rl")), Embedder(), knn,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "budget of 5000"}])
        try:
            await memory.flush()
        except ConfigError as error:
            assert "Graph Data Science" in str(error), error
        else:
            raise AssertionError("knn on Relate did not raise")
    finally:
        await memory.close()

    # The llm mapping with two LLMs (ADR 0075), with distill.skip_trivial on.
    class Other(ScriptedLLM):
        model_name = "other"

    mapped = config.with_values({"distill.enabled": True, "distill.model": "scripted", "distill.skip_trivial": True,
                                 "extract.enabled": True, "extract.model": "other"})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "mapped.rl")), Embedder(), mapped,
                    llm={"scripted": ScriptedLLM(), "other": Other()}, calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [
            {"role": "user", "content": "budget note"}, {"role": "assistant", "content": "Here it is."},
            {"role": "user", "content": "thanks"}])
        result = await memory.flush()
        assert result.complete and result.stage("distill").written == {"facts": 1, "trivial_targets": 1}, result
        assert result.stage("extract").written["entities_created"] == 2, result
    finally:
        await memory.close()

    # learn() switched on, and recall_procedures over what it wrote: pydantic and nothing heavy.
    learning = config.with_values({"learn.enabled": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "learn.rl")), Embedder(), learning,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        trace = await memory.reasoning.start_trace(scope, "add up the budget")
        step = await memory.reasoning.add_step(scope, trace.id, action="summed")
        await memory.reasoning.record_tool_call(scope, step.id, "calc", {"a": 1})
        await memory.reasoning.complete_trace(scope, trace.id, success=True)
        result = await memory.learn(Scope("u1"))
        assert result.complete and result.stage("learn").written["skills"] == 1, result
        assert (await memory.recall_procedures("add up the budget", Scope("u1"))).sections
    finally:
        await memory.close()
    assert "neo4j_agent_memory.write.learn" in sys.modules


asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
print(json.dumps({"loaded": loaded, "pydantic": "pydantic" in sys.modules}))
"""


# The schema-driven path is the one that loads neo4j-graphrag's components, and with
# them `neo4j` and `neo4j_graphrag.llm`: the price of extract.schema, paid only when it is set.
SCHEMA_SCRIPT = STAGE_SCRIPT.split("async def main():")[0] + r"""
async def main():
    config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4)).with_values(
        {"extract.enabled": True, "extract.schema": "general"})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "schema.rl")), Embedder(), config,
                    llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "my budget note"}])
        result = await memory.flush()
        assert result.complete and result.stage("extract").written["relations_related_to"] == 1, result
    finally:
        await memory.close()


asyncio.run(main())
print(json.dumps({"extractor": "neo4j_graphrag.components.entity_relation_extractor" in sys.modules}))
"""


def test_relate_path_imports_no_neo4j_graphrag_or_gds():
    result = subprocess.run([sys.executable, "-I", "-c", SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["loaded"] == []
    # A Memory with every write stage off, flush() included, imports nothing of the write path.
    assert report["write"] == [] and report["pydantic"] is False
    assert report["read_side"] == []  # reconciliation and summaries
    assert report["graph"] == []


def test_importing_the_package_does_not_load_the_engine():
    script = "import sys; import neo4j_agent_memory; print('neo4j_agent_memory.engine' in sys.modules)"
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_a_write_stage_on_relate_imports_no_neo4j_graphrag_or_gds():
    result = subprocess.run([sys.executable, "-I", "-c", STAGE_SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["loaded"] == []
    assert report["pydantic"] is True  # the stage's output model; the check above can see it


def test_the_schema_path_imports_graphrag_only_when_set():
    result = subprocess.run([sys.executable, "-I", "-c", SCHEMA_SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["extractor"] is True  # loaded here, and by no script above


# Rows 6, 15 and 8 on embedded Relate, over communities written with no GDS: the summaries
# step, the community leg, the Communities section and the spread leg load nothing heavy.
GRAPH_SCRIPT = STAGE_SCRIPT.split("async def main():")[0] + r"""
class Summarising(ScriptedLLM):
    async def ainvoke(self, input, response_format=None, **kwargs):
        return Reply(json.dumps({"title": "Budget work", "summary": "The user keeps budget notes."}))


async def main():
    from neo4j_agent_memory.write.communities import write_partition

    config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4)).with_values({
        "communities.summaries": True, "context.assemble": True, "context.community_leg": True,
        "context.communities": True, "context.communities_route": "always", "context.spread_leg": True,
        "context.expansion_min_entities": 1})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "graph.rl")), Embedder(), config,
                    llm=Summarising(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        message = (await memory.remember(scope, [{"role": "user", "content": "budget note for Acme and Rome"}]))[0]
        ids = [(await memory.long_term.add_entity(scope, name, "organization")).id for name in ("Acme", "Rome", "Oslo")]
        await memory.store.write("UNWIND $ids AS eid MATCH (m:Message {id: $mid}), (e:Entity {id: eid}) MERGE (m)-[:MENTIONS]->(e)",
                                 {"mid": message.id, "ids": ids})
        await write_partition(memory, "u1", [ids])
        result = await memory.flush()
        assert result.stage("community_summaries").written == {"summaries": 1}, result
        context = await memory.context("budget", Scope("u1"))
        assert context.section("communities") is not None, context
        assert {r.leg for r in context.legs} >= {"community", "spread", "route"}, context.legs
    finally:
        await memory.close()


asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
print(json.dumps({"loaded": loaded}))
"""

# Rows 14 and 8's GDS values on Neo4j: GDS is called through the store, never through the
# graphdatascience client, which is not imported.
GDS_SCRIPT = r"""
import asyncio, json, os, sys

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import Neo4jStore


async def main():
    store = Neo4jStore.connect(os.environ["NAM_TEST_NEO4J_URI"],
                               (os.environ.get("NAM_TEST_NEO4J_USER", "neo4j"), os.environ.get("NAM_TEST_NEO4J_PASSWORD", "not-a-real-password")),
                               os.environ.get("NAM_TEST_NEO4J_DATABASE", "neo4j"))
    await store.write("MATCH (n) DETACH DELETE n", {})
    for row in await store.read("SHOW CONSTRAINTS YIELD name RETURN name", {}):
        await store.write(f"DROP CONSTRAINT `{row['name']}`", {})
    for row in await store.read("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name", {}):
        await store.write(f"DROP INDEX `{row['name']}`", {})
    config = MemoryConfig(embedding=EmbeddingConfig(dimensions=4)).with_values({
        "communities.enabled": True, "context.assemble": True, "context.pagerank_leg": True})
    memory = Memory(store, config=config)
    try:
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        message = (await memory.remember(scope, [{"role": "user", "content": "budget note for Acme and Rome"}]))[0]
        ids = [(await memory.long_term.add_entity(scope, name, "organization")).id for name in ("Acme", "Rome")]
        await store.write("UNWIND $ids AS eid MATCH (m:Message {id: $mid}), (e:Entity {id: eid}) MERGE (m)-[:MENTIONS]->(e)",
                          {"mid": message.id, "ids": ids})
        result = await memory.flush()
        assert result.stage("communities").written["communities"] == 1, result
        context = await memory.context("Acme Rome budget", Scope("u1"))
        assert [r.status for r in context.legs if r.leg == "pagerank"] == ["ran"], context.legs
    finally:
        await memory.close()


asyncio.run(main())
print(json.dumps({"graphdatascience": sorted(m for m in sys.modules if m.split(".")[0] == "graphdatascience")}))
"""


def test_the_graph_values_on_relate_import_nothing_heavy():
    result = subprocess.run([sys.executable, "-I", "-c", GRAPH_SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["loaded"] == []


def _run_gds_probe() -> subprocess.CompletedProcess[str]:
    from support.neo4j_target import checked_neo4j_uri

    checked_neo4j_uri()
    return subprocess.run([sys.executable, "-I", "-c", GDS_SCRIPT], capture_output=True, text=True, timeout=120)


def test_the_gds_values_on_neo4j_never_import_the_client():
    result = _run_gds_probe()
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["graphdatascience"] == []


def test_gds_probe_needs_a_target(missing_target, monkeypatch):
    def unexpected_subprocess(*args, **kwargs):
        raise AssertionError("the GDS subprocess must not run without a test URI")

    monkeypatch.setattr(subprocess, "run", unexpected_subprocess)
    with missing_target:
        _run_gds_probe()


# The integration modules: importing the package loads none
# of the integration modules; the sync facade, the memory tools and the trace decorator over
# embedded Relate with no models load nothing heavy and none of neo4j-graphrag's base classes;
# memory_tools() then loads neo4j_graphrag.tool, and still nothing heavy.
INTEGRATION_SCRIPT = r"""
import json, os, sys, tempfile

import neo4j_agent_memory

INTEGRATION_MODULES = ("neo4j_agent_memory.api", "neo4j_agent_memory.sync", "neo4j_agent_memory.tools",
          "neo4j_agent_memory.graphrag", "neo4j_agent_memory.tracing")
report = {"package": sorted(m for m in INTEGRATION_MODULES if m in sys.modules)}

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory.tools import MEMORY_TOOLS, REASONING_TOOLS, call_tool_sync, memory_tools
from neo4j_agent_memory.tracing import tool, traced

HEAVY = ("neo4j", "neo4j_graphrag.llm", "graphdatascience")
BASES = ("neo4j_graphrag.message_history", "neo4j_graphrag.retrievers", "neo4j_graphrag.components",
         "neo4j_graphrag.generation", "neo4j_graphrag.tool")


def loaded(names):
    return sorted(m for m in sys.modules if any(m == n or m.startswith(n + ".") for n in names))


config = MemoryConfig(embedding=EmbeddingConfig(dimensions=4))
with SyncMemory(Memory(RelateStore(os.path.join(tempfile.mkdtemp(), "sync.rl")), config=config)) as memory:
    memory.setup()
    scope = Scope("u1", conversation_id="c1")
    memory.remember(scope, [{"role": "user", "content": "budget note"}])
    assert memory.search("budget", Scope("u1")).hits
    assert memory.context("budget", Scope("u1")).sources
    memory.short_term.get_conversation(scope)
    trace = memory.reasoning.start_trace(scope, "budget")
    step = memory.reasoning.add_step(scope, trace.id)
    memory.reasoning.record_tool_call(scope, step.id, "calc", {})
    memory.reasoning.complete_trace(scope, trace.id)
    for name, arguments in (("memory_remember", {"note": "a note"}), ("memory_search", {"query": "budget"}),
                            ("memory_context", {"question": "budget?"}), ("memory_start_trace", {"task": "t"})):
        assert "error" not in call_tool_sync(memory, scope, name, arguments)

    @tool
    def calc(x):
        return x + 1

    @traced(memory, scope)
    def agent(question):
        return str(calc(1))

    assert agent("add one") == "2"
    report["heavy"] = loaded(HEAVY)
    report["bases"] = loaded(BASES)
    tools = memory_tools(memory, scope, include=MEMORY_TOOLS + REASONING_TOOLS)
    assert tools[1].execute(query="budget")["results"]
    report["after_tools"] = loaded(HEAVY)
    report["tool_module"] = "neo4j_graphrag.tool" in sys.modules
print(json.dumps(report))
"""


def test_integrations_load_nothing_heavy():
    result = subprocess.run([sys.executable, "-I", "-c", INTEGRATION_SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["package"] == []  # importing neo4j_agent_memory loads no integration module
    assert report["heavy"] == [] and report["bases"] == []
    assert report["after_tools"] == [] and report["tool_module"] is True


def test_importing_the_graphrag_integration_is_where_the_heavy_modules_load():
    script = ("import sys, json; import neo4j_agent_memory.graphrag; "
              "print(json.dumps({'neo4j': 'neo4j' in sys.modules, 'core': 'neo4j_agent_memory.graphrag' in sys.modules}))")
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"neo4j": True, "core": True}

# The portable graph values on embedded Relate: the
# degree salience step, the salience feature leg and the paths section load nothing heavy; and
# with every value of the graph rows at its default, none of their modules is loaded.
PORTABLE_GRAPH_SCRIPT = GRAPH_SCRIPT.split("class Summarising")[0] + r"""
async def main():
    defaults = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "off.rl")), Embedder(),
                      MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4)))
    try:
        await defaults.setup()
        await defaults.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "Acme and Rome"}])
        await defaults.flush()
        await defaults.context("Acme and Rome", Scope("u1"))
    finally:
        await defaults.close()
    track = ("neo4j_agent_memory.write.analyse", "neo4j_agent_memory.write.salience", "neo4j_agent_memory.write.structural",
             "neo4j_agent_memory.graph_legs", "neo4j_agent_memory.analytics",
             # Resolution's graph-analytics parts.
             "neo4j_agent_memory.write.entity_structure", "neo4j_agent_memory.write.node_similarity",
             "neo4j_agent_memory.write.resolve_structure", "neo4j_agent_memory.write.link_prediction",
             "neo4j_agent_memory.write.betweenness")
    off = sorted(m for m in track if m in sys.modules)

    config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4)).with_values({
        "salience.enabled": True, "context.fusion": "rrf", "context.salience": True, "context.paths": True,
        "context.structural_leg": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "graph.rl")), Embedder(), config)
    try:
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        message = (await memory.remember(scope, [{"role": "user", "content": "Acme and Rome"}]))[0]
        acme = await memory.long_term.add_entity(scope, "Acme", "organization")
        rome = await memory.long_term.add_entity(scope, "Rome", "location")
        await memory.long_term.add_relationship(scope, acme.id, rome.id, "LOCATED_IN")
        await memory.store.write("UNWIND $ids AS eid MATCH (m:Message {id: $mid}), (e:Entity {id: eid}) MERGE (m)-[:MENTIONS]->(e)",
                                 {"mid": message.id, "ids": [acme.id, rome.id]})
        result = await memory.flush()
        assert result.stage("salience").written["users_run"] == 1, result
        context = await memory.context("Acme and Rome", Scope("u1"))
        assert context.section("paths") is not None, context
        assert {r.leg for r in context.legs} >= {"salience", "connect", "structural"}, context.legs
    finally:
        await memory.close()
    print(json.dumps({"off": off}))


asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
print(json.dumps({"loaded": loaded}))
"""


def test_portable_graph_values_on_relate_import_nothing_heavy_and_off_loads_nothing():
    result = subprocess.run([sys.executable, "-I", "-c", PORTABLE_GRAPH_SCRIPT], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert json.loads(lines[-2])["off"] == []
    assert json.loads(lines[-1])["loaded"] == []


# Retention: with the defaults
# neither retention module is loaded after setup, remember, flush, context and forget; with the
# step, both policies, the retrieval record and every reader on, on embedded Relate with no
# models, a flush, a context, a search, a second flush and `memory.retention`'s calls (ADR 0114)
# load nothing heavy. The defaults' Memory has `memory.retention` and loads nothing of it.
RETENTION_SCRIPT = PORTABLE_GRAPH_SCRIPT.split("async def main():")[0] + r"""
async def main():
    from datetime import datetime, timezone

    base = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4))
    defaults = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "off.rl")), Embedder(), base)
    try:
        await defaults.setup()
        await defaults.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "Acme and Rome"}])
        await defaults.flush()
        await defaults.context("Acme and Rome", Scope("u1"))
        await defaults.forget(Scope("u1", conversation_id="c1"))
    finally:
        await defaults.close()
    track = ("neo4j_agent_memory.retention", "neo4j_agent_memory.write.retention")
    off = sorted(m for m in track if m in sys.modules)

    config = base.with_values({
        "retention.enabled": True, "retention.by_age": True, "retention.by_relevance": True,
        "retention.relevance_rules": ["superseded", "covered_message"], "retention.record_retrievals": True,
        "context.assemble": True, "context.statements": True, "context.retention": "apply", "context.recency": True,
        "search.exclude_archived": True})
    memory = Memory(await RelateStore.open(os.path.join(tempfile.mkdtemp(), "retention.rl")), Embedder(), config)
    try:
        await memory.setup()
        scope = Scope("u1", conversation_id="c1")
        old = datetime(2024, 1, 1, tzinfo=timezone.utc)
        await memory.remember(scope, [{"role": "user", "content": "Acme and Rome", "created_at": old},
                                      {"role": "user", "content": "Acme again", "created_at": datetime.now(timezone.utc)}])
        result = await memory.flush()
        assert result.stage("retention").written["archived:age"] == 1, result
        context = await memory.context("Acme", Scope("u1"))
        assert {r.leg for r in context.legs} >= {"retention", "recency"}, context.legs
        await memory.search("Acme", Scope("u1"), kinds=["message"])
        await memory.flush()
        listed = await memory.retention.archived(Scope("u1"))  # ADR 0114, public since 2026-11-28
        assert [r.state for r in listed] == ["archived"], listed
        assert await memory.retention.reinstate(Scope("u1"), [listed[0].id]) == 1
        assert await memory.retention.clear(Scope("u1")) == 0
    finally:
        await memory.close()
    print(json.dumps({"off": off}))


asyncio.run(main())
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
print(json.dumps({"loaded": loaded}))
"""


def test_retention_values_on_relate_import_nothing_heavy_and_off_loads_nothing():
    result = subprocess.run([sys.executable, "-I", "-c", RETENTION_SCRIPT], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert json.loads(lines[-2])["off"] == []
    assert json.loads(lines[-1])["loaded"] == []


def test_the_core_imports_no_framework_and_depends_on_none():
    """The adapters' frameworks (ADR 0128: Pydantic AI, the reference; LangChain, the
    second) are the adapters' own dependencies: no core module imports them, and the
    core's pyproject names neither, in its dependencies or its extras."""
    import ast
    import tomllib
    from pathlib import Path

    root = Path(__file__).parents[1]
    frameworks = ("pydantic_ai", "langchain", "langchain_core", "langgraph")
    found = []
    for path in sorted((root / "src" / "neo4j_agent_memory").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            found += [f"{path.name}: {n}" for n in names if n.split(".")[0] in frameworks]
    assert found == []
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    requirements = list(project.get("dependencies", [])) + [r for extra in project.get("optional-dependencies", {}).values() for r in extra]
    assert not [r for r in requirements if r.lower().replace("_", "-").startswith(("pydantic-ai", "langchain", "langgraph"))]


# ADR 0114's `Retained` (review of 2026-11-28): exported from the package without loading retention,
# by a plain import and by a star-import alike, which reads every name in `__all__`.
STAR_SCRIPT = r"""
import json, sys
from neo4j_agent_memory import *  # noqa: F403

track = ("neo4j_agent_memory.retention", "neo4j_agent_memory.write.retention")
heavy = ("neo4j", "neo4j_graphrag", "graphdatascience")
loaded = sorted(m for m in track if m in sys.modules)
engines = sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in heavy))
from neo4j_agent_memory import retention  # what memory.retention.archived returns is the exported class

print(json.dumps({"retained": Retained is retention.Retained, "retention": loaded, "heavy": engines}))  # noqa: F405
"""


def test_a_star_import_exports_retained_and_loads_nothing_of_retention():
    result = subprocess.run([sys.executable, "-I", "-c", STAR_SCRIPT], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"retained": True, "retention": [], "heavy": []}


# The sync facade offers `memory.retention` as a namespace:
# building it on a defaults Memory, and calling another namespace, loads nothing of retention.
SYNC_RETENTION_SCRIPT = r"""
import json, os, sys, tempfile
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

track = ("neo4j_agent_memory.retention", "neo4j_agent_memory.write.retention")
config = MemoryConfig(embedding=EmbeddingConfig(dimensions=4))
with SyncMemory(Memory(RelateStore(os.path.join(tempfile.mkdtemp(), "sync.rl")), config=config)) as memory:
    memory.setup()
    memory.short_term.add_message(Scope("u1", conversation_id="c1"), "user", "budget note")
    before = sorted(m for m in track if m in sys.modules)
    assert memory.retention.archived(Scope("u1")) == []
    after = sorted(m for m in track if m in sys.modules)
print(json.dumps({"before": before, "after": after}))
"""


def test_the_sync_facades_retention_namespace_loads_retention_only_when_called():
    result = subprocess.run([sys.executable, "-I", "-c", SYNC_RETENTION_SCRIPT], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"before": [], "after": ["neo4j_agent_memory.retention"]}


# Judged outcomes: learn() with
# learn.judged_outcomes on, over a trace judged failed, never imports the outcome stage's module.
LEARN_JUDGED_SCRIPT = STAGE_SCRIPT.split("async def main():")[0] + r"""
async def main():
    config = MemoryConfig(embedding=EmbeddingConfig(model="duck", dimensions=4)).with_values(
        {"learn.enabled": True, "learn.judged_outcomes": True})
    store = await RelateStore.open(os.path.join(tempfile.mkdtemp(), "judged.rl"))
    memory = Memory(store, Embedder(), config, llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    try:
        await memory.setup()
        ids = []
        for n, success in enumerate((True, None)):
            scope = Scope("u1", conversation_id=f"c{n}")
            trace = await memory.reasoning.start_trace(scope, "add up the budget")
            step = await memory.reasoning.add_step(scope, trace.id, action="summed")
            await memory.reasoning.record_tool_call(scope, step.id, "calc", {"a": n})
            await memory.reasoning.complete_trace(scope, trace.id, success=success)
            ids.append(trace.id)
        await store.write("MATCH (rt:ReasoningTrace {id: $id}) SET rt.judgedVerdict = 'failed', rt.judgedReason = 'Wrong sum.', "
                          "rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt))", {"id": ids[1]})
        result = await memory.learn(Scope("u1"))
        assert result.complete and result.stage("learn").written["judged_failed"] == 1, result
    finally:
        await memory.close()


asyncio.run(main())
print(json.dumps({"outcome": "neo4j_agent_memory.write.outcome" in sys.modules,
                  "learn": "neo4j_agent_memory.write.learn" in sys.modules}))
"""


def test_learn_with_judged_outcomes_never_imports_the_outcome_stage():
    result = subprocess.run([sys.executable, "-I", "-c", LEARN_JUDGED_SCRIPT], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"outcome": False, "learn": True}
