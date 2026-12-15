"""Entity resolution's cascade, on both backends: exact and fuzzy names, vectors, the judge, property
evidence, and what merges, holds or blocks. Every model is a scripted fake; no real model is
called."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.write.resolve_candidates import Scored
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.resolve import (
    EXTRACT_OFF,
    JUDGE_V2,
    MERGE_IDENTIFYING,
    NOTHING_EXTRACTED,
    Action,
    Judgement,
    ResolveStage,
    _work_order,
    fuzzy,
    same_words,
    survivor,
    unmerge,
)
from neo4j_agent_memory.stores.base import abort_on_refusal
from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
from support.recording import BrokenLimits, RecordingStore
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply, judge_reply, rel

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
EXTRACT = BASE.with_values({"extract.enabled": True})
ON = EXTRACT.with_values({"resolve.enabled": True})
JUDGE = ON.with_values({"resolve.judge": True})
OTHER = axis(DIM - 1)  # every text the table does not name: far from every named vector


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def tilted(i: int, cos: float) -> list[float]:
    """A unit vector at cosine `cos` from axis(i)."""
    vector = [0.0] * DIM
    vector[i], vector[i + 1] = cos, math.sqrt(1 - cos * cos)
    return vector


class Names:
    """An embedder that gives each named text its chosen vector, and every other text OTHER."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def embed_query(self, text: str) -> list[float]:
        return self.table.get(text, OTHER)


# Pairs used below, with what the cascade makes of them.
CLOSE = {"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999)}  # folded fuzzy 1.0: merged
BAND = {"Lisbon": axis(2), "Lisboa": tilted(2, 0.7)}  # 0.6 * 0.85 + 0.4 * 0.833 = 0.843: review band


async def make(store: Any, *, cfg: MemoryConfig = ON, llm: Any = None, embedder: Any = None, **kwargs: Any) -> Memory:
    memory = Memory(store, embedder, cfg, llm=llm if llm is not None else ScriptedLLM(extract_reply()),
                    clock=kwargs.pop("clock", lambda: CLOCK), **kwargs)
    await memory.setup()
    return memory


def naming(*names: tuple[str, str]) -> Callable[[str], str]:
    """An extract reply listing each (name, type) whose name a TARGET line of the window holds."""
    def reply(text: str) -> str:
        found = [ent(n, t) for n, t in names if n in text]
        return json.dumps({"entities": found, "relations": []})

    return reply


async def say(memory: Memory, user: str, conversation: str, *texts: str, start: int = 0) -> None:
    await memory.remember(Scope(user, conversation_id=conversation), [
        {"id": f"{conversation}-{start + i}", "role": "user", "content": text, "created_at": T0 + timedelta(hours=start + i)}
        for i, text in enumerate(texts)])


async def entities(memory: Memory) -> dict[str, dict[str, Any]]:
    rows = await memory.store.read("MATCH (e:Entity) RETURN e.name AS name, properties(e) AS props", {})
    return {row["name"]: row["props"] for row in rows}


async def same_as(memory: Memory) -> list[dict[str, Any]]:
    rows = await memory.store.read(
        "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) RETURN a.name AS source, b.name AS target, properties(r) AS props", {})
    return sorted(rows, key=lambda r: (r["source"], r["target"]))


async def alias(store: Any, entity_id: str, norm: str) -> None:
    """An Alias node as NAMS writes one into a version 2 store: with its entity's userId (ADR 0250's
    hand-off), and no id."""
    await store.write("MATCH (e:Entity {id: $id}) MERGE (a:Alias {norm: $norm, entityId: e.id}) SET a.userId = e.userId "
                      "MERGE (a)-[:ALIAS_OF]->(e)", {"id": entity_id, "norm": norm})


@asynccontextmanager
async def fresh(store: Any, tmp_path: Any, name: str) -> AsyncIterator[Any]:
    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        yield store
        return
    other = await RelateStore.open(tmp_path / f"{name}.rl")
    try:
        yield other
    finally:
        await other.close()


def test_fuzzy_scores_are_difflibs():
    assert round(fuzzy("jon smith", "john smith"), 3) == 0.947
    assert fuzzy("maria lopez", "maria lópez") == 1.0  # accents folded
    assert round(fuzzy("lisbon", "lisboa"), 3) == 0.833
    assert fuzzy("lopez maria", "maria lopez") == 1.0  # token-sorted
    assert same_words("maria lopez", "lopez maría") and same_words("open ai", "openai")
    assert not same_words("maria garcia", "mario garcia") and not same_words("budget note", "budget notes")
    assert not same_words("new york", "new york city")
    schema = Judgement.model_json_schema()
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"same", "confidence"}
    with pytest.raises(ValueError):
        Judgement.model_validate_json('{"same": "yes", "confidence": 1.5}')


async def test_empty_semantic_mapping_keeps_resolution_decisions(store):
    """A semantic lookup that ran but found no hits must not disable name or property merges."""
    cfg = ON.with_values({"extract.schema": "general", "extract.properties": True, "resolve.properties": True})
    memory = await make(store, cfg=cfg, embedder=Names({}))
    stage = ResolveStage(memory)
    run = SimpleNamespace(memory=memory)
    e = {"id": "a", "name": "Maria Lopez"}
    same = Scored({"id": "b", "name": "Maria López"}, 1.0, "fuzzy")
    assert stage._can_merge(e, "maria lopez", same, False) is False
    assert stage._can_merge(e, "maria lopez", same, True) is True

    identifying = Scored({"id": "b", "name": "Different"}, 1.0, "fuzzy", identifying=MERGE_IDENTIFYING)
    assert stage._can_merge(e, "maria lopez", identifying, True) is True
    assert stage._can_reopen(identifying, semantic_ran=True)
    assert not stage._can_reopen(identifying, semantic_ran=False)

    # A zero vector has no cosine: the semantic step runs, but produces no score for the pair.
    e = {"id": "a", "type": "person", "name": "Maria Lopez", "aliases": [], "nameEmbedding": axis(0)}
    x = {"id": "b", "type": "person", "name": "Maria López", "aliases": [], "nameEmbedding": [0.0] * DIM}
    scored, ran = await stage.score_pair(run, Scope("u1"), e, x)
    assert ran is True
    assert scored is not None and scored.combined == pytest.approx(0.4)


# --- Off, and what resolve leaves alone -------------------------------------------------------


async def test_resolve_off_leaves_extracted_entities_alone(store):
    memory = await make(store, cfg=EXTRACT, llm=ScriptedLLM(naming(("Maria Lopez", "person"), ("Maria López", "person"))),
                        embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria López called again.")
    result = await memory.flush()
    assert [r.stage for r in result.stages] == ["extract"]
    found = await entities(memory)
    assert {"Maria Lopez", "Maria López"} <= set(found) and not any(e.get("mergedInto") for e in found.values())
    assert await same_as(memory) == [] and not any(e.get("nameEmbedding") for e in found.values())


async def test_resolve_without_extract_says_so(store):
    recording = RecordingStore(store)
    memory = Memory(recording, None, BASE.with_values({"resolve.enabled": True}), clock=lambda: CLOCK)
    await memory.setup()
    await say(memory, "u1", "c1", "Maria Lopez called.")
    recording.calls.clear()
    result = await memory.flush()
    (report,) = result.stages
    assert report.stage == "resolve" and report.windows == 0 and result.complete
    assert EXTRACT_OFF in report.notes and NOTHING_EXTRACTED in report.notes
    assert [call[0] for call in recording.calls if call[0] != "read"] == []  # no store write


async def test_type_strict(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Jordan", "person"), ("Jordan", "location"))),
                        embedder=Names({"Jordan": axis(3)}))
    await say(memory, "u1", "c1", "Jordan flew to Jordan.")
    await memory.flush()
    rows = await store.read("MATCH (e:Entity {name: 'Jordan'}) RETURN e.type AS type, e.mergedInto AS m ORDER BY type", {})
    assert rows == [{"type": "location", "m": None}, {"type": "person", "m": None}]
    assert await same_as(memory) == []


async def test_short_names_need_an_alias(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Ana", "person"), ("Anna", "person"))),
                        embedder=Names({"Ana": axis(4), "Anna": tilted(4, 0.999)}))
    await say(memory, "u1", "c1", "Ana met Anna.")
    await memory.flush()
    assert await same_as(memory) == [] and not any(e.get("mergedInto") for e in (await entities(memory)).values())


async def test_similar_names_with_distant_embeddings_stay_apart(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Maria Lopez", "person"), ("Mario Lopez", "person"))),
                        embedder=Names({"Maria Lopez": axis(0), "Mario Lopez": axis(3)}))
    await say(memory, "u1", "c1", "Maria Lopez and Mario Lopez are cousins.")
    result = await memory.flush()
    assert "merges" not in result.stage("resolve").written and await same_as(memory) == []


# A synthetic set written for this test. DISTINCT: different things
# whose names differ in one word, which a name embedding (it sees the name alone) puts as
# close as difflib does; each would score 0.94 to 0.97 and be merged on scores alone.
# SAME: one thing written two ways, with the same words once folded, reordered or respaced.
DISTINCT = [("Maria Garcia", "Mario Garcia", "person"), ("John Smith Jr", "John Smith Sr", "person"),
            ("Pixel 7", "Pixel 8", "object"), ("Room 101", "Room 102", "location")]
SAME = [("Maria Lopez", "Maria López", "person"), ("Lopez Maria", "Maria Lopez", "person"),
        ("Open AI", "OpenAI", "organization")]


async def test_names_that_differ_in_a_word_are_never_auto_merged(store, tmp_path):
    pairs = [*DISTINCT, *SAME]
    names = list(dict.fromkeys((n, kind) for a, b, kind in pairs for n in (a, b)))
    table = {**{a: axis(0) for a, _, _ in pairs}, **{b: tilted(0, 0.99) for _, b, _ in pairs}}
    for cfg in (ON, JUDGE):
        async with fresh(store, tmp_path, f"words-{cfg.resolve.judge}") as target:
            llm = judge_llm(judge_reply("no", 0.9), *names)
            memory = await make(target, cfg=cfg, llm=llm, embedder=Names(table))
            for i, (a, b, _) in enumerate(pairs):
                await say(memory, f"u{i}", f"c{i}a", f"{a} called.", f"{a} again.")
                await say(memory, f"u{i}", f"c{i}b", f"{b} wrote.")
            report = (await memory.flush()).stage("resolve")
            assert report.written.get("merges") == len(SAME) and report.written.get("held_for_review") == len(DISTINCT)
            edges = await target.read(
                "MATCH (x:Entity)-[r:SAME_AS]->(y:Entity) RETURN x.userId AS user, r.status AS status, "
                "r.confidence AS confidence, r.reviewedBy AS by", {})
            by_user = {row["user"]: row for row in edges}
            for i, (a, b, _) in enumerate(pairs):
                live = await target.read("MATCH (e:Entity {userId: $u}) WHERE e.mergedInto IS NULL RETURN e.name AS name",
                                         {"u": f"u{i}"})
                edge = by_user[f"u{i}"]
                if i < len(DISTINCT):
                    assert sorted(r["name"] for r in live) == sorted([a, b]), (a, b)
                    assert edge["confidence"] >= cfg.resolve.auto_merge  # scored for a merge, and held back
                    assert (edge["status"], edge["by"]) == (("rejected", "judge") if cfg.resolve.judge else ("pending", None))
                else:
                    assert [r["name"] for r in live] == [a], (a, b)
                    assert (edge["status"], edge["by"]) == ("confirmed", "resolver")
            # With the judge on, each held pair, and only those, was put to it.
            asked = [call[1]["content"] for call in llm.of("Judgement")]
            assert len(asked) == (len(DISTINCT) if cfg.resolve.judge else 0)


async def test_user_entity_is_never_resolved(store):
    llm = ScriptedLLM(extract_reply([ent("user"), ent("Tom")]))
    memory = await make(store, llm=llm, embedder=Names({}))
    scope = Scope("u1", conversation_id="c1")
    tom = await memory.long_term.add_entity(scope, "Tom", "person")
    user = await memory.long_term.add_entity(scope, "user", "person")
    # Aliases that would join them, both ways, as NAMS might have written them.
    for norm, entity in (("user", tom), ("tom", user)):
        await alias(store, entity.id, norm)
    await say(memory, "u1", "c1", "As a user, I asked Tom.")
    result = await memory.flush()
    assert "merges" not in result.stage("resolve").written and await same_as(memory) == []
    found = await entities(memory)
    assert found["user"].get("nameEmbedding") is None and found["Tom"].get("nameEmbedding") is not None


# --- Exact, merge and its record --------------------------------------------------------------


async def test_accent_folded_names_auto_merge(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Maria Lopez", "person"), ("Maria López", "person"))),
                        embedder=Names(CLOSE), clock=lambda: CLOCK)
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria Lopez again.")
    await say(memory, "u1", "c2", "Maria López wrote.")
    result = await memory.flush()
    assert result.stage("resolve").written == {"name_embeddings": 2, "merges": 1, "aliases": 1}
    found = await entities(memory)
    live, tombstone = found["Maria Lopez"], found["Maria López"]
    assert tombstone["mergedInto"] == live["id"] and tombstone["mergedAt"] == CLOCK and live.get("mergedInto") is None
    assert live["aliases"] == ["Maria López"] and live["mentionCount"] == 3
    aliases = await store.read("MATCH (a:Alias)-[:ALIAS_OF]->(e:Entity) RETURN a.norm AS norm, a.entityId AS id, e.name AS e", {})
    assert aliases == [{"norm": "maria lópez", "id": live["id"], "e": "Maria Lopez"}]
    (edge,) = await same_as(memory)
    props = edge["props"]
    assert (edge["source"], edge["target"]) == ("Maria López", "Maria Lopez")
    assert {k: props[k] for k in ("status", "method", "reviewedBy", "reviewedAt", "mergedAt", "createdAt")} == {
        "status": "confirmed", "method": "semantic", "reviewedBy": "resolver", "reviewedAt": CLOCK, "mergedAt": CLOCK,
        "createdAt": CLOCK}
    evidence = json.loads(props["evidence"])
    assert [e["method"] for e in evidence] == ["fuzzy", "semantic"] and evidence[0]["score"] == 1.0
    assert props["confidence"] >= 0.92


async def test_alias_match_is_exact(store, tmp_path):
    for embedder in (None, Names({})):
        async with fresh(store, tmp_path, f"alias-{embedder is None}") as target:
            memory = await make(target, llm=ScriptedLLM(naming(("Annie", "person"))), embedder=embedder)
            scope = Scope("u1", conversation_id="c1")
            silva = await memory.long_term.add_entity(scope, "Ana Silva", "person")
            await alias(target, silva.id, "annie")
            await say(memory, "u1", "c1", "Annie called.", "Annie again.")
            result = await memory.flush()
            assert result.stage("resolve").written.get("merges") == 1
            found = await entities(memory)
            # Ana Silva was stored explicitly, so it survives although Annie has the mentions (ADR 0082).
            assert found["Annie"]["mergedInto"] == found["Ana Silva"]["id"] and found["Ana Silva"].get("mergedInto") is None
            assert found["Ana Silva"]["aliases"] == ["Annie"] and found["Ana Silva"]["name"] == "Ana Silva"
            (edge,) = await same_as(memory)
            assert edge["props"]["method"] == "exact" and json.loads(edge["props"]["evidence"]) == [{"method": "exact", "score": 1.0}]


async def test_alias_lookup_is_scoped_to_the_user(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Ana", "person"))))
    silva = await memory.long_term.add_entity(Scope("alice"), "Ana Silva", "person")
    shared = await memory.long_term.add_entity(Scope(""), "Ana Costa", "person")
    for entity in (silva, shared):
        await alias(store, entity.id, "ana")
    await say(memory, "bob", "cb", "Ana called.")
    await memory.flush()
    assert await same_as(memory) == []
    bob = await store.read("MATCH (e:Entity {userId: 'bob'}) RETURN e.name AS name, e.mergedInto AS m", {})
    assert bob == [{"name": "Ana", "m": None}]
    # The shared scope's alias is the shared scope's: alice's entity is no candidate there either.
    await say(memory, "", "cs", "Ana called.")
    await memory.flush()
    (edge,) = await same_as(memory)
    assert ({edge["source"], edge["target"]}, edge["props"]["status"]) == ({"Ana", "Ana Costa"}, "confirmed")
    assert (await entities(memory))["Ana Silva"].get("mergedInto") is None
    rows = await store.read("MATCH (e:Entity) WHERE e.userId IS NULL AND e.mergedInto IS NOT NULL RETURN e.name AS name", {})
    assert rows == [{"name": "Ana"}]  # the explicitly stored entity survives (ADR 0082)


async def test_review_band_writes_pending_same_as(store):
    llm = ScriptedLLM(naming(("Lisbon", "location"), ("Lisboa", "location")))
    memory = await make(store, llm=llm, embedder=Names(BAND))
    await say(memory, "u1", "c1", "Lisbon is lovely.")
    await memory.flush()
    await say(memory, "u1", "c1", "Lisboa in June.", start=1)
    result = await memory.flush()
    assert result.stage("resolve").written.get("reviews") == 1 and "merges" not in result.stage("resolve").written
    (edge,) = await same_as(memory)
    assert (edge["source"], edge["target"]) == ("Lisboa", "Lisbon")  # the newer entry points at the existing one
    props = edge["props"]
    assert props["status"] == "pending" and 0.78 <= props["confidence"] < 0.92
    assert "reviewedBy" not in props and "reviewedAt" not in props and "mergedAt" not in props
    found = await entities(memory)
    assert not any(e.get("mergedInto") for e in found.values()) and not found["Lisbon"].get("aliases")
    # The open review edge is left as it is by a later examination.
    await say(memory, "u1", "c1", "Lisboa again.", start=2)
    assert "reviews" not in (await memory.flush()).stage("resolve").written


async def test_without_embedder_fuzzy_never_auto_merges(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Jon Smith", "person"), ("John Smith", "person"))))
    await say(memory, "u1", "c1", "John Smith called.")
    await say(memory, "u1", "c2", "Jon Smith wrote.")
    result = await memory.flush()
    report = result.stage("resolve")
    # 0.947 is above auto_merge: held back, and counted so.
    assert report.written == {"reviews": 1, "held_for_review": 1}
    assert "semantic step skipped: no embedder is configured" in report.notes
    (edge,) = await same_as(memory)
    assert edge["props"]["status"] == "pending" and edge["props"]["method"] == "fuzzy"
    assert round(edge["props"]["confidence"], 3) == 0.947


async def test_pending_forget_drops_name_embeddings_without_counting_them(store):
    memory = await make(store, embedder=Names({"Name": axis(0)}))
    stage = ResolveStage(memory)
    run = runner.StageRun(memory, stage, asyncio.Semaphore(1))
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u-embeddings"})

    made = await stage.candidates.name_embeddings(run, Scope("u-embeddings"), [{"id": "e", "name": "Name"}])

    assert made == {} and run.report().written == {}
    assert run.report().dropped == {"the user is being forgotten": 1}


async def test_forget_drops_a_resolve_review_without_a_successful_action(store, monkeypatch):
    memory = await make(store, llm=ScriptedLLM(naming(("Jon Smith", "person"), ("John Smith", "person"))))
    await say(memory, "u-review", "c1", "John Smith called.")
    await say(memory, "u-review", "c2", "Jon Smith wrote.")
    started, release = asyncio.Event(), asyncio.Event()
    original_decide = ResolveStage._decide
    original_act = ResolveStage._act_on
    actions = []

    async def delayed(self, *args, **kwargs):
        started.set()
        await release.wait()
        return await original_decide(self, *args, **kwargs)

    async def capture(self, *args, **kwargs):
        acted = await original_act(self, *args, **kwargs)
        actions.append(acted)
        return acted

    monkeypatch.setattr(ResolveStage, "_decide", delayed)
    monkeypatch.setattr(ResolveStage, "_act_on", capture)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-review")), timeout=5)
    release.set()
    result = await flushing

    assert [a.action for a in actions] == [Action.OPEN]
    assert result.stage("resolve").written == {}
    assert result.stage("resolve").dropped["the user is being forgotten"] >= 1
    assert await same_as(memory) == []


@pytest.mark.parametrize("verdict", ["yes", "no"])
async def test_forget_drops_a_resolve_judgement_without_an_outcome(store, monkeypatch, verdict):
    llm = ScriptedLLM(naming(("Jon Smith", "person"), ("John Smith", "person")),
                      by_format={"Judgement": judge_reply(verdict, 1.0)})
    memory = await make(store, cfg=JUDGE, llm=llm)
    await say(memory, "u-judge", "c1", "John Smith called.")
    await say(memory, "u-judge", "c2", "Jon Smith wrote.")
    started, release = asyncio.Event(), asyncio.Event()
    original_ask = ResolveStage._ask
    original_judge = ResolveStage._judge
    outcomes = []

    async def delayed(self, run, messages):
        answer = await original_ask(self, run, messages)
        started.set()
        await release.wait()
        return answer

    async def capture(self, *args, **kwargs):
        outcome = await original_judge(self, *args, **kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(ResolveStage, "_ask", delayed)
    monkeypatch.setattr(ResolveStage, "_judge", capture)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-judge")), timeout=5)
    release.set()
    result = await flushing

    assert outcomes == [None]
    assert not {"reviews", "rejections", "merges"} & result.stage("resolve").written.keys()
    assert result.stage("resolve").dropped["the user is being forgotten"] >= 1
    assert await same_as(memory) == []
    assert await store.read("MATCH (n) WHERE n.userId = 'u-judge' RETURN count(n) AS n", {}) == [{"n": 0}]


# --- The candidate lookup is cut to what the entity index accepts -------------------------------------


async def test_an_entity_name_past_what_the_index_accepts_does_not_stop_flush(store):
    """An entity another writer stored, with a name of 1,100 distinct words, mentioned by a message:
    the fuzzy step's keyword lookup is cut to what the entity index accepts on the engine (1,024
    terms on Relate; 512 distinct terms on Neo4j, whose index covers two properties), so flush()
    resolves it and the conversations after it. Before, the engine refused the query (Relate: `more
    than 1024 clauses`) on every flush, and no cursor moved past the conversation."""
    memory = await make(store, llm=ScriptedLLM(naming(("Maria Lopez", "person"))))
    await say(memory, "u1", "c1", "hello there")
    await say(memory, "u1", "c2", "Maria Lopez called.")
    name = " ".join(f"w{i}" for i in range(1100))
    await store.write("MATCH (m:Message {id: 'c1-0'}) CREATE (e:Entity {id: 'long', userId: 'u1', name: $name, "
                      "normName: $name, type: 'concept', aliases: []}) CREATE (m)-[:MENTIONS]->(e)", {"name": name})
    for _ in range(2):
        result = await memory.flush()
        assert not result.stage("resolve").failed
    assert {"Maria Lopez", name} <= set(await entities(memory))
    cursors = await store.read("MATCH (c:PipelineMeta) WHERE c.stage = 'resolve' RETURN c.conversationId AS c", {})
    assert {"c1", "c2"} <= {row["c"] for row in cursors}


async def test_the_candidate_lookup_is_cut_as_a_search_is(store, tmp_path):
    """The lookup is cut as every keyword query is: to the store's declared `fulltext_limits` for the
    entity index and to `search.fulltext_max_terms`, repeats dropped first. No report changes."""
    from support.fulltext import LimitedStore

    names = (("Ana Maria Ana Lopez Garcia", "person"), ("Rui Costa", "person"))
    for n, (cfg, expected) in enumerate(((ON, ["ana maria lopez", "rui costa"]),
                                         (ON.with_values({"search.fulltext_max_terms": 2}), ["ana maria", "rui costa"]))):
        async with fresh(store, tmp_path, f"cut-{n}") as plain:
            limited = LimitedStore(plain, (4, 3))
            memory = await make(limited, llm=ScriptedLLM(naming(*names)), cfg=cfg)
            await say(memory, "u1", "c1", "Ana Maria Ana Lopez Garcia and Rui Costa met.")
            report = (await memory.flush()).stage("resolve")
            assert sorted(limited.sent(Q.RESOLVE_FULLTEXT_CANDIDATES)) == expected
            assert not report.failed and report.notes == ("semantic step skipped: no embedder is configured",)


async def test_a_broken_fulltext_limits_still_raises_from_flush(store):
    """With resolve on and keyword search on, the cascade's lookup meets the broken
    `fulltext_limits()` and `flush()` raises the `StoreError` it is wrapped in."""
    from neo4j_agent_memory import StoreError

    memory = await make(BrokenLimits(store), llm=ScriptedLLM(naming(("Maria Lopez", "person"))),
                        embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez called.")
    with pytest.raises(StoreError, match=r"BrokenLimits\.fulltext_limits raised RuntimeError: no limits here"):
        await memory.flush()


# --- The judge ----------------------------------------------------------------------------------


def judge_llm(answer: Callable[[str], str] | None, *names: tuple[str, str], fail: bool = False) -> ScriptedLLM:
    llm = ScriptedLLM(naming(*names), by_format={"Judgement": answer or judge_reply("no", 0.5)})
    if fail:
        llm.fail = lambda text: "Entry B" in text  # the judge's calls only
    return llm


async def test_judge_decides_the_review_band(store, tmp_path):
    lisbon = (("Lisbon", "location"), ("Lisboa", "location"))
    cases = [("yes", 0.9, "merged"), ("no", 0.9, "rejected"), ("yes", 0.6, "pending")]
    for same, confidence, outcome in cases:
        async with fresh(store, tmp_path, f"judge-{same}-{confidence}") as target:
            llm = judge_llm(judge_reply(same, confidence), *lisbon)
            memory = await make(target, cfg=JUDGE, llm=llm, embedder=Names(BAND))
            await say(memory, "u1", "c1", "Lisbon is lovely, I said.", "Lisbon again.")  # more mentions: Lisbon survives
            await memory.flush()
            await say(memory, "u1", "c1", "Lisboa in June.", start=2)
            await memory.flush()
            (call,) = llm.of("Judgement")
            # judge-v2 is the default (ADR 0121); judge-v1's text is
            # pinned by tests/test_memory_regressions.py and test_write_properties.py's judge tests.
            assert call[0] == {"role": "system", "content": JUDGE_V2.replace("{type}", "location")}
            assert call[1]["content"].startswith("Entry A\nName: Lisboa\nOther names: none\nDescription: none\nMentioned in:\n"
                                                 "- [2023-05-10] user: Lisboa in June.\n\nEntry B\nName: Lisbon\n")
            (edge,) = await same_as(memory)
            props = edge["props"]
            verdict = json.loads(props["evidence"])[-1]
            assert verdict == {"method": "llm", "answer": same, "confidence": confidence}
            found = await entities(memory)
            if outcome == "merged":
                assert props["status"] == "confirmed" and props["method"] == "llm" and props["reviewedBy"] == "judge"
                assert found["Lisboa"]["mergedInto"] == found["Lisbon"]["id"]
            elif outcome == "rejected":
                assert props["status"] == "rejected" and props["reviewedBy"] == "judge" and props["reviewedAt"] == CLOCK
            else:
                assert props["status"] == "pending" and "reviewedBy" not in props
            # Decided, or judged once: never put to the judge again.
            await say(memory, "u1", "c1", "Lisboa and Lisbon.", start=3)
            await memory.flush()
            assert len(llm.of("Judgement")) == 1


async def test_judge_switched_on_later_decides_old_pending_pairs(store):
    names = (("Lisbon", "location"), ("Lisboa", "location"))
    memory = await make(store, llm=ScriptedLLM(naming(*names)), embedder=Names(BAND))
    await say(memory, "u1", "c1", "Lisbon is lovely.", "Lisboa in June.")
    await memory.flush()
    assert (await same_as(memory))[0]["props"]["status"] == "pending"
    llm = judge_llm(judge_reply("yes", 0.95), *names)
    later = await make(store, cfg=JUDGE, llm=llm, embedder=Names(BAND))
    await engine.reset_stage(later, "resolve", Scope("u1"))
    await later.flush()
    assert len(llm.of("Judgement")) == 1
    assert (await same_as(later))[0]["props"]["status"] == "confirmed"


async def test_decided_pairs_are_not_decided_again(store):
    names = (("Lisbon", "location"), ("Lisboa", "location"))
    llm = judge_llm(judge_reply("no", 0.99), *names)
    memory = await make(store, cfg=JUDGE, llm=llm, embedder=Names(BAND))
    await say(memory, "u1", "c1", "Lisbon is lovely.", "Lisboa in June.")
    await memory.flush()
    before = await same_as(memory)
    await engine.reset_stage(memory, "resolve", Scope("u1"))
    await say(memory, "u1", "c2", "Lisboa again.")
    await memory.flush()
    assert len(llm.of("Judgement")) == 1 and await same_as(memory) == before


async def test_partial_unit_failure_resumes(store):
    names = (("Maria Lopez", "person"), ("Maria López", "person"), ("Lisbon", "location"), ("Lisboa", "location"))
    llm = judge_llm(judge_reply("yes", 0.9), *names, fail=True)
    memory = await make(store, cfg=JUDGE.with_values({"flush.attempts": 1}), llm=llm, embedder=Names({**CLOSE, **BAND}))
    await say(memory, "u1", "c1", "Maria Lopez and Lisbon.", "Maria Lopez and Lisbon again.")
    await say(memory, "u1", "c2", "Maria López wrote.", "Lisboa in June.")
    with pytest.raises(ProcessingError) as caught:
        await memory.flush()
    report = caught.value.result.stage("resolve")
    assert report.written.get("merges") == 1 and len(report.failed) == 1
    found = await entities(memory)
    assert found["Maria López"]["mergedInto"] == found["Maria Lopez"]["id"]  # kept
    cursors = {r["conversationId"]: r for r in await store.read(Q.STAGE_CURSORS, {"stage": "resolve"})}
    assert cursors["c1"]["throughId"] == "c1-1"
    assert "c2" not in cursors or (cursors["c2"]["throughIndex"] is None and cursors["c2"]["lastError"])
    llm.fail = None
    result = await memory.flush()
    report = result.stage("resolve")
    assert result.complete and report.written.get("merges") == 1 and len(llm.of("Judgement")) == 2
    confirmed = [(e["source"], e["target"]) for e in await same_as(memory) if e["props"]["status"] == "confirmed"]
    assert sorted(confirmed) == [("Lisboa", "Lisbon"), ("Maria López", "Maria Lopez")]  # the first merge was not redone
    found = await entities(memory)
    assert found["Lisboa"]["mergedInto"] == found["Lisbon"]["id"]


# --- Provenance, direction, incrementality --------------------------------------------------


async def test_merge_keeps_provenance_on_the_tombstone(store):
    cfg = ON.with_values({"distill.enabled": True})
    table = {**CLOSE, "Acme": axis(5), "Porto": axis(6)}
    llm = ScriptedLLM(by_format={
        "Extracted": lambda text: json.dumps({
            "entities": [ent(n, t) for n, t in (("Maria Lopez", "person"), ("Maria López", "person"),
                                                ("Acme", "organization"), ("Porto", "location")) if n in text],
            "relations": [r for r in (rel("Maria Lopez", "Acme", "WORKS_AT"), rel("Maria López", "Porto", "LIVES_IN"))
                          if r["source"] in text]}),
        "Distilled": lambda text: json.dumps({"items": [item("fact", 1, "Maria López lives in Porto.", subject="Maria López",
                                                             predicate="lives in", object="Porto")] if "Porto" in text else []}),
    })
    memory = await make(store, cfg=cfg, llm=llm, embedder=Names(table))
    await say(memory, "u1", "c1", "Maria Lopez works at Acme.", "Maria Lopez again.")
    await say(memory, "u1", "c2", "Maria López lives in Porto.")
    await memory.flush()
    found = await entities(memory)
    tombstone, live = found["Maria López"], found["Maria Lopez"]
    assert tombstone["mergedInto"] == live["id"]
    to_tombstone = await store.read(
        "MATCH (x)-[r]->(e:Entity {name: 'Maria López'}) RETURN type(r) AS type, coalesce(x.text, x.id) AS source", {})
    assert sorted((r["type"], r["source"]) for r in to_tombstone) == [("ABOUT", "Maria López lives in Porto."),
                                                                      ("MENTIONS", "c2-0")]
    rows = await store.read("MATCH (s:Entity)-[r]->(t:Entity) WHERE type(r) IN ['WORKS_AT', 'LIVES_IN'] "
                            "RETURN s.name AS s, type(r) AS type, t.name AS t, r.method AS method, r.sourceMessages AS src", {})
    assert sorted((r["s"], r["type"], r["t"], r["method"], tuple(r["src"])) for r in rows) == [
        ("Maria Lopez", "LIVES_IN", "Porto", "merge", ("c2-0",)),   # copied to the survivor
        ("Maria Lopez", "WORKS_AT", "Acme", "llm", ("c1-0",)),
        ("Maria López", "LIVES_IN", "Porto", "llm", ("c2-0",)),     # kept on the tombstone
    ]
    related = await memory.long_term.get_related_entities(Scope("u1"), live["id"])
    assert sorted(e.name for e in related) == ["Acme", "Porto"]


@pytest.mark.parametrize("resolver", [False, True])
async def test_merge_copies_only_caller_properties(store, resolver):
    reply = extract_reply([ent("Maria López"), ent("Acme", "organization")],
                          [rel("Maria López", "Acme", "WORKS_AT")])
    memory = await make(store, cfg=EXTRACT, llm=ScriptedLLM(reply), embedder=Names(CLOSE))
    scope = Scope("u1")
    live = await memory.long_term.add_entity(scope, "Maria Lopez", "person")
    await say(memory, "u1", "c1", "Maria López works at Acme.")
    await memory.flush()
    # A store written before validation could also contain caller-supplied stamps.
    await store.write("MATCH ()-[r:WORKS_AT]->() SET r.since=2024, r.ontologyRevision='old', r.stage='old'", {})
    if resolver:
        resolving = await make(store, embedder=Names(CLOSE))
        assert (await resolving.flush()).stage("resolve").written["merges"] == 1
    else:
        duplicate = (await entities(memory))["Maria López"]
        await memory.long_term.merge_duplicate_entities(scope, duplicate["id"], live.id)
    [row] = await store.read(
        "MATCH (:Entity {id:$id})-[r:WORKS_AT]->() RETURN properties(r) AS props", {"id": live.id})
    props = row["props"]
    assert props["method"] == "merge" and props["since"] == 2024
    assert "stage" not in props and "ontologyRevision" not in props
    # Only the resolver explicitly unions extracted sources, separately from caller properties.
    assert props.get("sourceMessages") == (["c1-0"] if resolver else None)


async def test_merge_direction_is_deterministic(store, tmp_path):
    names = (("Maria Lopez", "person"), ("Maria López", "person"))
    results = []
    for clock, (more, fewer) in ((T0, ("Maria Lopez", "Maria López")), (CLOCK, ("Maria López", "Maria Lopez"))):
        async with fresh(store, tmp_path, f"direction-{more}") as target:
            memory = await make(target, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE), clock=lambda c=clock: c)
            await say(memory, "u1", "c1", f"{more} called.", f"{more} again.", f"{fewer} wrote.")
            await memory.flush()
            found = await entities(memory)
            assert found[fewer]["mergedInto"] == found[more]["id"]  # the entity with more mentions survives
    # A tie goes to the smaller id, whatever the clock.
    for clock in (T0, CLOCK):
        async with fresh(store, tmp_path, f"tie-{clock.year}") as target:
            memory = await make(target, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE), clock=lambda c=clock: c)
            await say(memory, "u1", "c1", "Maria Lopez called.", "Maria López wrote.")
            await memory.flush()
            found = await entities(memory)
            ids = sorted(e["id"] for e in found.values() if e["name"].startswith("Maria"))
            results.append({e["name"]: e.get("mergedInto") for e in found.values()})
            assert [e["id"] for e in found.values() if e.get("mergedInto")] == [ids[1]]
    assert results[0] == results[1]


async def test_incremental_backlog(store):
    names = (("Maria Lopez", "person"), ("Maria López", "person"))
    memory = await make(store, cfg=EXTRACT, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria Lopez again.")
    await memory.flush()
    await say(memory, "u1", "c2", "Maria López wrote.")
    await memory.flush()
    assert await same_as(memory) == []
    later = await make(store, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE))
    result = await later.flush()
    assert result.stage("resolve").windows == 2 and result.stage("resolve").written.get("merges") == 1
    assert result.stage("extract").windows == 0
    found = await entities(later)
    assert found["Maria López"]["mergedInto"] == found["Maria Lopez"]["id"]


async def test_resolve_never_runs_past_extract(store):
    llm = ScriptedLLM(naming(("Maria Lopez", "person")), fail=lambda text: "third" in text)
    memory = await make(store, cfg=ON.with_values({"extract.window_size": 1, "flush.attempts": 1}), llm=llm,
                        embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez one.", "Maria Lopez two.", "Maria Lopez third.")
    with pytest.raises(ProcessingError):
        await memory.flush()
    extract = (await store.read(Q.STAGE_CURSORS, {"stage": "extract"}))[0]
    resolve = (await store.read(Q.STAGE_CURSORS, {"stage": "resolve"}))[0]
    assert extract["throughId"] == "c1-1" and resolve["throughId"] == "c1-1"


async def test_unmerge_restores_the_source(store):
    table = {**CLOSE, "Porto": axis(6)}
    llm = ScriptedLLM(lambda text: json.dumps({
        "entities": [ent(n, t) for n, t in (("Maria Lopez", "person"), ("Maria López", "person"), ("Porto", "location"))
                     if n in text],
        "relations": [rel("Maria López", "Porto", "LIVES_IN")] if "Porto" in text else []}))
    memory = await make(store, llm=llm, embedder=Names(table))
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria Lopez again.")
    await say(memory, "u1", "c2", "Maria López lives in Porto.")
    await memory.flush()
    found = await entities(memory)
    source, target = found["Maria López"], found["Maria Lopez"]
    assert source["mergedInto"] == target["id"]
    await unmerge(memory, Scope("u1"), source["id"])
    found = await entities(memory)
    assert found["Maria López"].get("mergedInto") is None and found["Maria López"].get("mergedAt") is None
    assert not found["Maria Lopez"].get("aliases") and found["Maria Lopez"]["mentionCount"] == 2
    assert found["Maria López"]["mentionCount"] == 1
    assert await store.read("MATCH (a:Alias) RETURN count(a) AS n", {}) == [{"n": 0}]
    rows = await store.read("MATCH (s:Entity)-[r:LIVES_IN]->(t:Entity) RETURN s.name AS s", {})
    assert [r["s"] for r in rows] == ["Maria López"]  # the copy is gone, the source's own edge stays
    (edge,) = await same_as(memory)
    assert (edge["props"]["status"], edge["props"]["reviewedBy"]) == ("rejected", "undo")
    # The resolver does not merge them again.
    await engine.reset_stage(memory, "resolve", Scope("u1"))
    await memory.flush()
    assert (await entities(memory))["Maria López"].get("mergedInto") is None
    with pytest.raises(ValueError, match="not a merged entity"):
        await unmerge(memory, Scope("u1"), source["id"])


async def test_explicit_merge_is_unchanged(store):
    recording = RecordingStore(store)
    memory = Memory(recording, None, ON, clock=lambda: CLOCK)
    await memory.setup()
    scope = Scope("u1", conversation_id="c1")
    a = await memory.long_term.add_entity(scope, "Ana", "person")
    b = await memory.long_term.add_entity(scope, "Ana Silva", "person")
    recording.calls.clear()
    await memory.long_term.merge_duplicate_entities(Scope("u1"), a.id, b.id)
    batches = [call[1] for call in recording.calls if call[0] == "write_batch"]
    assert [[cypher for cypher, _ in batch] for batch in batches] == [[
        abort_on_refusal(Q.FORGET_WRITE_GUARD, WRITE_GUARD_REASONS), Q.ENTITY_MERGE, Q.ENTITY_MERGE_REPOINT,
    ]]
    assert await same_as(memory) == []


async def test_run_stage_resolves_the_entities_of_those_messages(store):
    names = (("Maria Lopez", "person"), ("Maria López", "person"))
    memory = await make(store, cfg=EXTRACT, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria Lopez again.", "Maria López wrote.")
    await memory.flush()
    on = await make(store, llm=ScriptedLLM(naming(*names)), embedder=Names(CLOSE))
    report = await engine.run_stage(on, "resolve", Scope("u1", conversation_id="c1"), ["c1-2"])
    assert report.written.get("merges") == 1
    assert await store.read(Q.STAGE_CURSORS, {"stage": "resolve"}) == []  # no cursor read or written


# --- Which entity survives a merge (ADR 0082; the origin marker, ADR 0084) -------------------


def test_the_survivor_rule():
    explicit, extracted = {"id": "b", "mentionCount": 0}, {"id": "a", "mentionCount": 9}
    origins = {"a": "extract", "b": None}
    assert survivor(explicit, extracted, origins) == (explicit, extracted)
    assert survivor(extracted, explicit, origins) == (explicit, extracted)
    # Two of the same kind: more mentions, then the smaller id.
    for kind in (None, "extract"):
        same = {"a": kind, "b": kind}
        assert survivor(explicit, extracted, same) == (extracted, explicit)
        assert survivor({"id": "b", "mentionCount": 2}, {"id": "a", "mentionCount": 2}, same)[0]["id"] == "a"


def test_resolve_messages_omits_an_entity_whose_message_is_not_listed():
    """An entity mentioned by a message outside `message_ids` gets no rank,
    and is left out, rather than silently examined last."""
    rows = [{"messageId": "m-outside", "entityId": "e1"}, {"messageId": "m1", "entityId": "e1"},
            {"messageId": "m0", "entityId": "e2"}, {"messageId": "m-outside-only", "entityId": "e3"}]
    assert _work_order(rows, ["m0", "m1"]) == ["e2", "e1"]


async def test_an_explicit_entity_survives_a_merge_whatever_the_mentions(store):
    memory = await make(store, llm=ScriptedLLM(lambda text: json.dumps({
        "entities": [ent("Maria López", "person", "A woman the user met at the clinic.")] if "López" in text else [],
        "relations": []})), embedder=Names(CLOSE))
    scope = Scope("u1", conversation_id="c1")
    stored = await memory.long_term.add_entity(scope, "Maria Lopez", "person", description="The user's dentist.")
    await say(memory, "u1", "c1", "Maria López called.", "Maria López again.", "Maria López wrote.")
    result = await memory.flush()
    assert result.stage("resolve").written.get("merges") == 1
    found = await entities(memory)
    live, tombstone = found["Maria Lopez"], found["Maria López"]
    assert live["id"] == stored.id and live.get("mergedInto") is None and tombstone["mergedInto"] == stored.id
    assert tombstone["mentionCount"] == 3 and live["mentionCount"] == 3  # its mentions are counted on the survivor
    # The explicit entity's name and description stay; the extracted name is an alias.
    assert (live["name"], live["canonicalName"], live["description"]) == ("Maria Lopez", "Maria Lopez", "The user's dentist.")
    assert live["aliases"] == ["Maria López"]
    aliases = await store.read("MATCH (a:Alias)-[:ALIAS_OF]->(e:Entity) RETURN a.norm AS norm, e.id AS id", {})
    assert aliases == [{"norm": "maria lópez", "id": stored.id}]
    assert live.get("origin") is None and tombstone["origin"] == "extract"
    (edge,) = await same_as(memory)
    assert (edge["source"], edge["target"], edge["props"]["status"]) == ("Maria López", "Maria Lopez", "confirmed")
    reached = await memory.long_term.get_entity_by_name(Scope("u1"), "Maria López")
    assert reached.id == stored.id and reached.description == "The user's dentist."


async def test_a_merge_that_adds_an_alias_and_description_replaces_one_revision(store):
    memory = await make(store, llm=ScriptedLLM(extract_reply([ent("Maria López", "person", "The dentist.")])),
                        embedder=Names(CLOSE))
    original = await memory.long_term.add_entity(Scope("u1"), "Maria Lopez", "person")
    await say(memory, "u1", "c1", "Maria López called.")
    result = await memory.flush()
    assert result.stage("resolve").written["merges"] == 1
    live = (await entities(memory))["Maria Lopez"]
    assert live["stage"] == "resolve" and "model" not in live and "prompt" not in live
    assert live["description"] == "The dentist." and live["aliases"] == ["Maria López"]
    assert live["identifier"] == original.identifier and live["rev"] != original.rev
    assert live["parentRevs"] == [original.rev]


async def test_two_explicit_entities_merge_by_mentions(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Maria Lopez", "person"), ("Maria López", "person"))),
                        embedder=Names(CLOSE))
    scope = Scope("u1", conversation_id="c1")
    lopez = await memory.long_term.add_entity(scope, "Maria Lopez", "person")
    accented = await memory.long_term.add_entity(scope, "Maria López", "person")
    await say(memory, "u1", "c1", "Maria López called.", "Maria López again.", "Maria Lopez wrote.")
    await memory.flush()
    found = await entities(memory)
    # Extraction named both, and marked neither (it marks only what it creates): both are explicit.
    assert found["Maria Lopez"].get("origin") is None and found["Maria López"].get("origin") is None
    assert found["Maria Lopez"]["mergedInto"] == accented.id and found["Maria López"].get("mergedInto") is None
    assert lopez.id != accented.id


async def test_add_entity_makes_an_extracted_entity_explicit_only_with_a_stage_on(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Ana", "person"))))
    scope = Scope("u1", conversation_id="c1")
    await say(memory, "u1", "c1", "Ana called.")
    await memory.flush()
    assert (await entities(memory))["Ana"]["origin"] == "extract"
    # Every stage off: add_entity sends ENTITIES_WRITE alone, as before, and the marker stays.
    recording = RecordingStore(store)
    await Memory(recording, None, BASE, clock=lambda: CLOCK).long_term.add_entity(scope, "Ana", "person", description="A friend.")
    (batch,) = [call for call in recording.calls if call[0] == "write_batch"]
    guard = abort_on_refusal(Q.FORGET_WRITE_GUARD, WRITE_GUARD_REASONS)
    assert [cypher for cypher, _ in batch[1]] == [guard, Q.ENTITIES_WRITE]
    assert (await entities(memory))["Ana"]["origin"] == "extract"
    # A stage on: the caller's store makes it explicit.
    recording = RecordingStore(store)
    await Memory(recording, None, ON, clock=lambda: CLOCK).long_term.add_entity(scope, "Ana", "person")
    (batch,) = [call for call in recording.calls if call[0] == "write_batch"]
    assert [cypher for cypher, _ in batch[1]] == [guard, Q.ENTITIES_WRITE, Q.ENTITY_EXPLICIT_WRITE]
    ana = (await entities(memory))["Ana"]
    assert ana.get("origin") is None and ana["description"] == "A friend."


async def test_add_entity_on_a_merged_away_name_makes_both_explicit(store):
    memory = await make(store, llm=ScriptedLLM(naming(("Maria Lopez", "person"), ("Maria López", "person"))),
                        embedder=Names(CLOSE))
    await say(memory, "u1", "c1", "Maria Lopez called.", "Maria Lopez again.", "Maria López wrote.")
    await memory.flush()
    found = await entities(memory)
    assert found["Maria López"]["mergedInto"] == found["Maria Lopez"]["id"]
    assert {found[n]["origin"] for n in ("Maria Lopez", "Maria López")} == {"extract"}
    entity = await memory.long_term.add_entity(Scope("u1"), "Maria López", "person")
    assert entity.id == found["Maria Lopez"]["id"]  # the write went to the live entity
    after = await entities(memory)
    assert after["Maria Lopez"].get("origin") is None and after["Maria López"].get("origin") is None


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("kind", ["KNOWS", "works with"])
async def test_unmerge_retires_only_copied_relationship_support(store, config, method, kind):
    from test_forget_levels import _merge_pair, references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer", agent_id="a")
    add = memory.long_term.add_entity
    source = await add(owner, "Duplicate", "person")
    target = await add(owner, "Target", "person")
    other = await add(owner, "Other", "person")
    link = memory.long_term.add_relationship
    original = await link(writer, source.id, other.id, kind, properties={"note": "original"})
    incoming = await link(writer, other.id, source.id, kind, properties={"note": "copied"})
    # A write by the same agent and user on the destination is independent.
    destination = await link(writer, other.id, target.id, kind, properties={"note": "earlier"})
    support = ("MATCH (:Entity)<-[o:SUPPORTED_BY]-(c:EntityContribution)-[p:TARGETS]->(:Entity) "
               "RETURN c.entityId AS id, c.rev AS rev, o.note AS position, p.note AS note ORDER BY id")
    edges = ("MATCH (:Entity)-[r]->(:Entity) WHERE r.id IS NOT NULL RETURN r.id AS id, r.note AS note")
    before = await store.read(support, {})
    assert len(before) == 3
    await _merge_pair(memory, source, target, method)
    merged = await store.read(support, {})
    copies = [r for r in merged if r not in before]
    assert len(merged) == 5 and {r["note"] for r in copies} == {"original", "copied"}
    assert all(r["position"] > 0 for r in merged)
    assert {r["id"]: r["note"] for r in await store.read(edges, {})}[destination.id] == "copied"
    later = Scope("later", agent_id="a")
    await link(later, other.id, target.id, kind, properties={"note": "latest"})
    await memory.review.unmerge(Scope.workspace(), source.id, by="reviewer")
    expected = {original.id: "original", incoming.id: "copied", destination.id: "latest"}
    assert {r["id"]: r["note"] for r in await store.read(edges, {})} == expected
    after = await store.read(support, {})
    assert [r for r in after if r["note"] != "latest"] == before
    assert {(r["id"], r["rev"], r["actor"]) for r in await references(store)} == {
        (r["id"], r["rev"], "reviewer") for r in copies}
    await memory.forget(Scope("later"))
    assert await store.read(support, {}) == before
    expected[destination.id] = "earlier"
    assert {r["id"]: r["note"] for r in await store.read(edges, {})} == expected
    await memory.forget(Scope("writer"))
    assert not await store.read(support, {})
    assert not await store.read("MATCH (c:EntityContribution {source:'relationship'}) RETURN c.id", {})
    assert not await store.read(edges, {})
    assert {(r["id"], r["rev"]) for r in await references(store)} == {
        (r["id"], r["rev"]) for r in [*copies, *after]}


async def test_unmerge_preserves_independent_relationship_messages(store, config):
    from test_forget_levels import _merge_pair

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner = Scope("owner")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    await memory.remember(Scope("v", "run"), [{"id": key, "role": "user", "content": key}
                                             for key in ("original", "later")])
    edge = await memory.long_term.add_relationship(Scope("u"), source.id, other.id, "KNOWS",
                                                    properties={"note": "private"})
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=['original']", {"id": edge.id})
    await _merge_pair(memory, source, target, "confirm")
    await store.write("MATCH (:Entity {id:$id})-[r:KNOWS]->() SET r.sourceMessages=r.sourceMessages + 'later'",
                      {"id": target.id})
    await memory.review.unmerge(Scope.workspace(), source.id)
    query = ("MATCH (:Entity {id:$id})-[r:KNOWS]->() "
             "RETURN r.sourceMessages AS sources, r.note AS note, r.method AS method")
    assert await store.read(query, {"id": target.id}) == [dict(sources=["later"], note=None, method="llm")]
    assert await store.read(query, {"id": source.id}) == [dict(sources=["original"], note="private", method="explicit")]
    await memory.forget(Scope("u"))
    await memory.forget(owner)
    assert await store.read(query, {"id": target.id}) == [dict(sources=["later"], note=None, method="llm")]


async def test_unmerge_relationship_after_writer_erasure_removes_last_copied_message(store, config):
    from test_forget_levels import _merge_pair, references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    edge = await memory.long_term.add_relationship(writer, source.id, other.id, "KNOWS", properties={"note": "private"})
    await memory.remember(Scope("v", "run"), [{"id": "m", "role": "user", "content": "evidence"}])
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=['m']", {"id": edge.id})
    await _merge_pair(memory, source, target, "confirm")
    support = await store.read("MATCH (c:EntityContribution {forUserId:'writer'}) "
                               "RETURN c.entityId AS id, c.rev AS rev", {})
    assert len(support) == 2
    await memory.forget(writer)
    assert {(r["id"], r["rev"]) for r in await references(store)} == {(r["id"], r["rev"]) for r in support}
    assert not await store.read("MATCH (c:EntityContribution {source:'relationship'}) RETURN c.id", {})
    edges = ("MATCH (s:Entity)-[r:KNOWS]->() RETURN s.name AS name, r.sourceMessages AS sources, "
             "r.method AS method, r.note AS note ORDER BY name")
    original = dict(name="Source", sources=["m"], method="llm", note=None)
    assert await store.read(edges, {}) == [original, dict(original, name="Target")]
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await store.read(edges, {}) == [original]
    assert not await memory.long_term.get_related_entities(owner, target.id)
    assert [e.id for e in await memory.long_term.get_related_entities(owner, source.id)] == [other.id]


async def test_unmerge_retires_target_after_creator_erasure(store, config):
    from test_forget_levels import references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    edge = await memory.long_term.add_relationship(writer, source.id, other.id, "KNOWS", properties={"note": "keep"})
    await memory.long_term.merge_duplicate_entities(owner, source.id, target.id)
    await memory.forget(owner)
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await memory.long_term.get_entity_by_name(writer, "Target") is None
    assert (await memory.long_term.get_entity(writer, source.id)).merged_into is None
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id AS id, r.note AS note", {}) == [
        {"id": edge.id, "note": "keep"}]
    assert {r["id"] for r in await references(store) if r["rev"] is None} == {target.identifier}
    await memory.forget(writer)
    assert not await store.read("MATCH (e:Entity) RETURN e.id", {})


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("middle_support", [False, True])
async def test_unmerge_relationship_keeps_repointed_member(store, config, method, middle_support):
    from test_forget_levels import _merge_pair, references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    member, middle, target, other = [await memory.long_term.add_entity(owner, name, "person")
                                    for name in ("Member", "Middle", "Target", "Other")]
    link = memory.long_term.add_relationship
    if middle_support:
        await link(writer, other.id, member.id, "KNOWS", properties={"note": "member"})
        await link(writer, other.id, middle.id, "KNOWS", properties={"note": "middle"})
    else:
        await link(writer, member.id, other.id, "KNOWS", properties={"note": "member"})
    await _merge_pair(memory, member, middle, method)
    support = ("MATCH (s:Entity)<-[:SUPPORTED_BY]-(c:EntityContribution)-[p:TARGETS]->(t:Entity) "
               "RETURN CASE WHEN s.name='Other' THEN t.name ELSE s.name END AS name, "
               "p.note AS note, c.entityId AS id, c.rev AS rev")
    copies = [r for r in await store.read(support, {}) if r["name"] == "Middle" and r["note"] == "member"]
    assert len(copies) == 1
    await _merge_pair(memory, middle, target, method)
    copies.extend(r for r in await store.read(support, {}) if r["name"] == "Target")
    await memory.review.unmerge(Scope.workspace(), middle.id)
    assert (await memory.long_term.get_entity(owner, member.id)).merged_into == target.id
    assert [e.id for e in await memory.long_term.get_related_entities(owner, target.id)] == [other.id]
    edges = "MATCH (s:Entity)-[r:KNOWS]-(:Entity {name:'Other'}) RETURN s.name AS name, r.note AS note"
    expected = {"Member": "member", "Target": "member"}
    if middle_support:
        expected["Middle"] = "middle"
    for query in (edges, support):
        rows = await store.read(query, {})
        assert len(rows) == len(expected) and {r["name"]: r["note"] for r in rows} == expected
    await memory.review.unmerge(Scope.workspace(), member.id)
    del expected["Target"]
    for query in (edges, support):
        rows = await store.read(query, {})
        assert len(rows) == len(expected) and {r["name"]: r["note"] for r in rows} == expected
    assert {(r["id"], r["rev"]) for r in await references(store)} == {(r["id"], r["rev"]) for r in copies}


@pytest.mark.parametrize("method", ["direct", "confirm"])
async def test_unmerge_relationship_preserves_overlapping_messages(store, config, method):
    from test_forget_levels import _merge_pair

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner = Scope("owner")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    for entity in (source, target):
        edge = await memory.long_term.add_relationship(owner, entity.id, other.id, "KNOWS")
        messages = ["shared", "copied"] if entity == source else ["shared"]
        await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=$messages",
                          {"id": edge.id, "messages": messages})
    query = "MATCH (:Entity {id:$id})-[r:KNOWS]->() RETURN r.sourceMessages AS sources"
    await _merge_pair(memory, source, target, method)
    expected = ["shared", "copied"] if method == "confirm" else ["shared"]
    assert await store.read(query, {"id": target.id}) == [{"sources": expected}]
    updated = await memory.long_term.add_relationship(owner, target.id, other.id, "KNOWS")
    assert "mergedMessages" not in updated.properties
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await store.read(query, {"id": target.id}) == [{"sources": ["shared"]}]
    assert await store.read(query, {"id": source.id}) == [{"sources": ["shared", "copied"]}]


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("undo_first", ["source", "target"])
async def test_unmerge_relationship_copied_at_both_ends(store, config, method, undo_first):
    from test_forget_levels import _merge_pair, references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    s, t, o, p = [await memory.long_term.add_entity(owner, name, "person") for name in "STOP"]
    link = memory.long_term.add_relationship
    original = await link(writer, s.id, o.id, "KNOWS", properties={"note": "private"})
    await memory.remember(Scope("writer", "run"), [{"id": "m", "role": "user", "content": "evidence"}])
    await store.write("MATCH (m:Message {id:'m'}), (s:Entity)-[r:KNOWS {id:$id}]->(o:Entity) "
                      "SET r.sourceMessages=['m'] CREATE (m)-[:MENTIONS]->(s), (m)-[:MENTIONS]->(o)",
                      {"id": original.id})
    await link(writer, o.id, s.id, "works with", properties={"note": "private"})
    await link(owner, p.id, t.id, "works with", properties={"note": "independent"})
    edges = ("MATCH (a:Entity)-[r]->(b:Entity) WHERE r.id IS NOT NULL "
             "RETURN a.name + b.name AS ends, r.note AS note")
    support = ("MATCH (a:Entity)<-[o:SUPPORTED_BY]-(c:EntityContribution)-[v:TARGETS]->(b:Entity) "
               "RETURN a.name + b.name AS ends, v.note AS note, o.note AS position, c.entityId AS id, c.rev AS rev")
    before = await store.read(support, {})
    await _merge_pair(memory, s, t, method)
    await _merge_pair(memory, o, p, method)
    copies = [r for r in await store.read(support, {}) if r not in before]

    async def check(pairs):
        expected = {ends: "private" for pair in pairs for ends in (pair, pair[::-1])}
        rows = await store.read(support, {})
        assert len(rows) == len(expected) + 1 and all(r["position"] > 0 for r in rows)
        assert {r["ends"]: r["note"] for r in rows if r["note"] == "private"} == expected
        expected.setdefault("PT", "independent")
        assert {r["ends"]: r["note"] for r in await store.read(edges, {})} == expected
        messages = await store.read("MATCH (a:Entity)-[r:KNOWS]->(b:Entity) WHERE 'm' IN r.sourceMessages "
                                    "RETURN a.name + b.name AS ends", {})
        assert {r["ends"] for r in messages} == (set(pairs) if method == "confirm" else {"SO"})
        retired = {(r["id"], r["rev"]) for r in copies if r not in rows}
        assert {(r["id"], r["rev"]) for r in await references(store)} == retired

    await check(["SO", "SP", "TO", "TP"])
    first, last = (s, o) if undo_first == "source" else (o, s)
    await memory.review.unmerge(Scope.workspace(), first.id)
    await check(["SO", "SP" if first == s else "TO"])
    await memory.review.unmerge(Scope.workspace(), last.id)
    await check(["SO"])
    assert all(row in before for row in await store.read(support, {}))
    await memory.forget(writer)
    assert await store.read(edges, {}) == [{"ends": "PT", "note": "independent"}]
    assert await store.read(support, {}) == [r for r in before if r["note"] == "independent"]
