"""Every model-calling stage and the assembled context in one Memory, on both backends: the llm
mapping resolves each stage's model, reconciliation and summaries read what the stages wrote,
communities and their summaries are read by the sections, traces and decisions are learned, and
`forget` takes all of it. Scripted fakes and deterministic embedders only; no real model is
called. The Graph Data Science step itself (`communities.enabled`) is not used: the communities
are put in place with `write_partition`, so everything runs on both backends."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM, axis
from graph_seed import entity, fact, groups
from graph_seed import say as mention
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import context as CX
from neo4j_agent_memory.context import GUIDANCE
from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller
from neo4j_agent_memory.write import communities as C
from neo4j_agent_memory.write import runner
from test_community_summaries import echo
from test_learn import BOOKING, POLICY, Embedder, record
from test_write_reconcile import judge, pairs_of
from test_write_summarize import summarizer
from write_fakes import LearnLLM, ScriptedLLM, distill_reply, item, learn_reply, targets

T0 = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
U = Scope("u1")
GROUPS = [["Ana", "Bruno", "Carla"], ["Dmitri", "Eva", "Femi"]]

# Every stage that calls a model, each on its own entry of one mapping (ADR 0075).
EVERY_STAGE = BASE.with_values({
    "distill.enabled": True, "distill.model": "a",
    "reconcile.enabled": True, "reconcile.model": "b",
    "summarize.enabled": True, "summarize.model": "c",
    "communities.summaries": True, "communities.model": "d",
    "learn.enabled": True, "learn.model": "e", "learn.rules": True, "learn.prompt": "skills-v2", "learn.decisions": True,
    "flush.attempts": 1,
})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def ticking(start: datetime = T0):
    ticks = iter(range(100000))
    return lambda: start + timedelta(seconds=next(ticks))


def models() -> dict[str, Any]:
    return {
        "a": ScriptedLLM(distill_reply, model_name="a"),
        "b": ScriptedLLM(by_format={"Reconciled": judge()}, model_name="b"),
        "c": ScriptedLLM(by_format={"Summary": summarizer}, model_name="c"),
        "d": ScriptedLLM(by_format={"CommunitySummary": echo}, model_name="d"),
        "e": LearnLLM(model_name="e"),
    }


async def everything(store: Any, cfg: MemoryConfig = EVERY_STAGE, llms: dict[str, Any] | None = None,
                     calls: Any = None) -> tuple[Memory, dict[str, Any], dict[str, str]]:
    """u1's memory from every track: two conversations of messages that name entities (c1, c2),
    two communities, an agent run in each conversation; flushed and learned."""
    llms = llms if llms is not None else models()
    memory = Memory(store, Embedder(), cfg, llm=llms, clock=ticking(), **({"calls": calls} if calls else {}))
    await memory.setup()
    ids = await groups(memory, "u1", GROUPS, conversation="c1")
    await mention(memory, "u1", "Dmitri moved to Porto", [ids["Dmitri"]], conversation="c2", at=T0 + timedelta(days=1))
    await mention(memory, "u1", "Eva plays chess on Sundays", [ids["Eva"]], conversation="c2", at=T0 + timedelta(days=1, hours=1))
    ids.update(zip(("community:A", "community:B"), await C.write_partition(
        memory, "u1", [[ids[n] for n in g] for g in GROUPS])))
    # Each run's conversation holds the same system prompt, the trusted text rules come from (ADR 0103).
    ids["trace:c1"] = await record(memory, "u1", "c1", "Change booking", BOOKING, policy=POLICY)
    ids["trace:c2"] = await record(memory, "u1", "c2", "Change booking again", BOOKING, policy=POLICY)
    result = await memory.flush()
    assert result.complete, result
    learned = await memory.learn(U)
    assert learned.complete, learned
    return memory, llms, ids


async def labels_left(store: Any) -> list[str]:
    rows = await store.read("MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label ORDER BY label", {})
    return [row["label"] for row in rows]


async def count(store: Any, cypher: str, **params: Any) -> int:
    return int((await store.read(cypher, params))[0]["n"])


# --- The llm mapping resolves every new stage's model, each metered under its own name ----------


async def test_every_new_stage_runs_on_its_own_entry_and_is_ledgered_under_its_name(store):
    calls = ModelCaller(MemoryCache())
    memory, llms, _ = await everything(store, calls=calls)
    formats = {name: {getattr(f, "__name__", None) for f in llm.formats} for name, llm in llms.items()}
    assert formats == {"a": {"Distilled"}, "b": {"Reconciled"}, "c": {"Summary"}, "d": {"CommunitySummary"},
                       "e": {"Learned"}}
    chat = {(row.stage, row.model) for row in calls.ledger.rows() if row.model != "test-embedder"}
    assert chat == {("distill", "a"), ("reconcile", "b"), ("summarize", "c"), ("community_summaries", "d"), ("learn", "e")}


async def test_a_mapping_entry_s_params_are_what_learn_s_settings_digest_reads(store):
    """learn() distils a family again when its settings change; with a mapping, the settings
    are those of learn.model's entry, not of the mapping."""
    cfg = BASE.with_values({"learn.enabled": True, "learn.model": "e"})
    first = Memory(store, Embedder(), cfg, llm={"e": LearnLLM(model_name="e", model_params={"temperature": 0})},
                   clock=ticking())
    await first.setup()
    await record(first, "u1", "c1", "Change booking", BOOKING)
    assert (await first.learn(U)).stage("learn").model_calls == 1
    again = Memory(store, Embedder(), cfg, llm={"e": LearnLLM(model_name="e", model_params={"temperature": 0})},
                   clock=ticking(T0 + timedelta(days=1)))
    assert (await again.learn(U)).stage("learn").model_calls == 0  # nothing changed
    changed = Memory(store, Embedder(), cfg, llm={"e": LearnLLM(model_name="e", model_params={"temperature": 1})},
                     clock=ticking(T0 + timedelta(days=2)))
    assert (await changed.learn(U)).stage("learn").model_calls == 1  # the entry's params changed


# --- forget() over what every track writes ----------------------------------------------------


async def test_forgetting_a_conversation_and_then_the_user_over_every_enabled_stage(store):
    memory, _, ids = await everything(store)
    c1 = Scope("u1", conversation_id="c1")
    before = {
        "observations": await count(store, "MATCH (c:Conversation {id: 'c1'})-[:HAS_OBSERVATION]->(o) RETURN count(o) AS n"),
        "decisions": await count(store, "MATCH (d:Statement:Decision {conversationId: 'c1'}) RETURN count(d) AS n"),
        "summaries": await count(store, "MATCH (c:Community) WHERE c.summary IS NOT NULL RETURN count(c) AS n"),
        "rules": await count(store, "MATCH (s:Statement:Rule) RETURN count(s) AS n"),
    }
    assert all(n > 0 for n in before.values()), before
    await memory.forget(c1)
    # What goes with the conversation: its messages and statements (learned decisions of its
    # run included), its agent run, its summaries and its stage cursors.
    for label in ("Message", "Statement", "ReasoningTrace", "Observation", "Reflection"):
        assert await count(store, f"MATCH (n:{label}) WHERE n.conversationId = 'c1' RETURN count(n) AS n") == 0, label
    assert await count(store, "MATCH (c:Conversation {id: 'c1'}) RETURN count(c) AS n") == 0
    assert await count(store, "MATCH (p:PipelineMeta) WHERE p.conversationId = 'c1' RETURN count(p) AS n") == 0
    # What stays (ADR 0078 rejected): the entities and communities; ADR 0100 clears the community
    # summaries and takes the learned skill drawn from c1's run, and keeps the rule, which c2's
    # system prompt also holds.
    assert await count(store, "MATCH (e:Entity {userId: 'u1'}) RETURN count(e) AS n") == len(GROUPS[0]) + len(GROUPS[1]) + 1
    assert await count(store, "MATCH (c:Community {userId: 'u1'}) RETURN count(c) AS n") == 2
    assert await count(store, "MATCH (c:Community) WHERE c.summary IS NOT NULL RETURN count(c) AS n") == 0  # cleared
    assert await count(store, "MATCH (s:Skill {userId: 'u1'}) RETURN count(s) AS n") == 0
    assert await count(store, "MATCH (s:Statement:Rule) RETURN count(s) AS n") == before["rules"]
    assert await count(store, "MATCH (:Statement:Rule)-[:GROUNDED_IN]->(m:Message) RETURN count(m) AS n") == before["rules"]
    # The other conversation is untouched.
    assert await count(store, "MATCH (m:Message {conversationId: 'c2'}) RETURN count(m) AS n") > 0
    assert await count(store, "MATCH (d:Statement:Decision {conversationId: 'c2'}) RETURN count(d) AS n") > 0
    assert await count(store, "MATCH (c:Conversation {id: 'c2'})-[:HAS_OBSERVATION]->(o) RETURN count(o) AS n") > 0
    # A reconciliation link whose closer went is repaired: no validUntil without a closed link.
    assert await count(store, "MATCH (s:Statement) WHERE s.validUntil IS NOT NULL AND NOT EXISTS "
                              "{ MATCH (s)-[r:SUPERSEDED_BY]->(:Statement) WHERE r.closed = true } RETURN count(s) AS n") == 0
    await memory.forget(U)
    # The shared registry and content-free deletion records survive the erasure.
    assert await count(store, "MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n") == 0
    assert await labels_left(store) == ["PipelineMeta", "Tombstone", "Tool"]
    assert await count(store, "MATCH (p:PipelineMeta {id:'forget:u1'}) WHERE p.erasedAt IS NOT NULL RETURN count(p) AS n") == 1
    assert await count(store, "MATCH (p:PipelineMeta) WHERE p.stage IS NOT NULL RETURN count(p) AS n") == 0


# --- Superseded statements in what the other tracks read --------------------------------------


async def supersede(store: Any, user: str, earlier: str, later: str) -> None:
    await store.write(Q.SUPERSEDED_BY_WRITE, {"userId": user, "decisions": [{"earlierId": earlier, "laterId": later, "props": {
        "id": f"rc-{earlier}", "closed": True, "stage": "reconcile", "method": "judge", "prompt": "reconcile-v1",
        "probability": 0.9}}]})


async def test_hide_leaves_out_a_superseded_statement_the_spread_leg_brings(store):
    """The graph legs feed the Statements section's fusion before reconciliation's selection."""
    cfg = BASE.with_values({"context.assemble": True, "context.statements": True, "context.spread_leg": True,
                            "context.expansion_min_entities": 1})
    memory = Memory(store, config=cfg)
    await memory.setup()
    ana = await entity(memory, "u1", "Ana")
    eva = await entity(memory, "u1", "Eva")
    await memory.long_term.add_relationship(U, ana, eva, "KNOWS")
    await mention(memory, "u1", "Ana went hiking in the hills", [ana])
    old = await fact(memory, "u1", "Eva owns a tent.", [eva], at=T0)
    new = await fact(memory, "u1", "Eva owns a canoe.", [eva], at=T0 + timedelta(days=1))
    await supersede(store, "u1", old, new)

    async def shown(mode: str) -> list[str]:
        reader = Memory(store, config=cfg.with_values({"context.statements_superseded": mode}), read_only=True)
        context = await reader.context("hiking", U)
        assert next(r for r in context.legs if r.kind == "statement" and r.leg == "spread").status == "ran"
        return [line.sources[0] for line in context.section("statements").lines]

    assert set(await shown("show")) == {old, new}
    assert await shown("hide") == [new]


async def test_a_community_summary_leaves_out_a_fact_reconciliation_closed(store):
    cfg = BASE.with_values({"communities.summaries": True, "flush.attempts": 1})
    model = ScriptedLLM(by_format={"CommunitySummary": echo})
    memory = Memory(store, config=cfg, llm=model)
    await memory.setup()
    ids = await groups(memory, "u1", [["Ana", "Bruno", "Carla"]])
    await C.write_partition(memory, "u1", [[ids["Ana"], ids["Bruno"], ids["Carla"]]])
    old = await fact(memory, "u1", "Ana lives in Lisbon.", [ids["Ana"]], at=T0)
    new = await fact(memory, "u1", "Ana lives in Porto.", [ids["Ana"]], at=T0 + timedelta(days=1))
    await supersede(store, "u1", old, new)
    assert (await memory.flush()).complete
    (sent,) = [call[-1]["content"] for call in model.of("CommunitySummary")]
    assert "Ana lives in Porto." in sent and "Lisbon" not in sent


async def test_a_superseded_decision_is_not_a_precedent(store):
    """learn's precedent pass skips a decision a later one replaced."""
    cfg = BASE.with_values({"learn.enabled": True, "learn.rules": True, "learn.prompt": "skills-v2", "learn.decisions": True})
    memory = Memory(store, Embedder(), cfg, llm=LearnLLM(), clock=ticking())
    await memory.setup()
    text = "Chose to call find_booking."
    vector = Embedder().embed_query(text)
    for sid in ("d-a-old", "d-b-new"):
        await store.write("CREATE (:Statement:Decision {id: $id, userId: 'u1', text: $text, chosen: 'find_booking', "
                          "alternatives: [], saidAt: $at, embedding: $vector, precedentCheckedAt: $at})",
                          {"id": sid, "text": text, "at": datetime(2026, 1, 1, tzinfo=timezone.utc), "vector": vector})
    await supersede(store, "u1", "d-a-old", "d-b-new")
    await record(memory, "u1", "c1", "Change booking", BOOKING)
    report = (await memory.learn(U)).stage("learn")
    assert report.written["decisions"] == 1 and report.written["precedents"] == 1
    rows = await store.read("MATCH (d:Statement:Decision {origin: 'learn'})-[:HAS_PRECEDENT]->(p) RETURN p.id AS id", {})
    assert [row["id"] for row in rows] == ["d-b-new"]


async def test_reconciliation_never_pairs_a_distilled_decision_with_a_learned_one(store):
    """A decision learn() drew from an agent's run (origin 'learn') is not one of the user's
    statements: reconciliation leaves it out of its candidates, so no link touches it, while
    two of the user's own decisions are still paired."""
    learned_text = "Chose to call find_booking."
    said = "Chose to call the airlines."  # the same length: the same vector under Embedder
    assert len(said) == len(learned_text)

    def distiller(window: str) -> str:
        return json.dumps({"items": [item("decision", n, said if "first" in body else said.replace("airlines", "agencies"),
                                          chosen="the airlines", alternatives=["waiting"])
                                     for n, _, body in targets(window)]})

    def every_pair_supersedes(content: str) -> str:
        return json.dumps({"decisions": [{"pair": n, "relation": "supersedes", "confidence": 0.95, "reason": "changed"}
                                         for n, _, _ in pairs_of(content)]})

    cfg = BASE.with_values({"learn.enabled": True, "learn.rules": True, "learn.prompt": "skills-v2", "learn.decisions": True,
                            "distill.enabled": True, "distill.kinds": ["fact", "decision"], "reconcile.enabled": True})
    model = ScriptedLLM(distiller, by_format={"Reconciled": every_pair_supersedes, "Learned": learn_reply})
    memory = Memory(store, Embedder(), cfg, llm=model, clock=ticking())
    await memory.setup()
    await record(memory, "u1", "c0", "Change booking", BOOKING)
    assert (await memory.learn(U)).stage("learn").written["decisions"] == 1
    later = T0 + timedelta(days=30)
    await memory.remember(Scope("u1", conversation_id="c1"), [
        {"id": "c1-0", "role": "user", "content": "first: I decided to call the airlines.", "created_at": later},
        {"id": "c1-1", "role": "user", "content": "then: I decided to call the agencies.", "created_at": later + timedelta(hours=1)}])
    result = await memory.flush()
    assert result.complete and result.stage("distill").written.get("decisions") == 2, result
    learned = [row["id"] for row in await store.read("MATCH (d:Statement:Decision {origin: 'learn'}) RETURN d.id AS id", {})]
    assert len(learned) == 1
    assert await count(store, "MATCH (d:Statement {id: $id})-[r:SUPERSEDED_BY|CONTRADICTS]-() RETURN count(r) AS n",
                       id=learned[0]) == 0
    # The user's own two decisions are compared and linked as before.
    assert await count(store, "MATCH (a:Statement:Decision)-[r:SUPERSEDED_BY]->(b:Statement:Decision) "
                              "WHERE a.origin IS NULL AND b.origin IS NULL RETURN count(r) AS n") == 1


# --- Summaries of two tracks in one context, and the guidance note at their head -----------------


async def test_outline_and_communities_sections_together_and_after_forget(store):
    memory, _, ids = await everything(store)
    cfg = memory.config.with_values({
        "context.assemble": True, "context.token_budget": 4000, "context.guidance": True,
        "context.outline": True, "context.outline_when": "always",
        "context.communities": True, "context.communities_route": "always",
        "context.traces": True, "context.statements": True, "context.contradictions": True,
    })
    facts = [row["id"] for row in await store.read(
        "MATCH (s:Statement:Fact {userId: 'u1'}) RETURN s.id AS id ORDER BY s.saidAt, id LIMIT 2", {})]
    await store.write(Q.CONTRADICTS_WRITE, {"userId": "u1", "decisions": [{"earlierId": facts[0], "laterId": facts[1], "props": {
        "id": "rc-x", "stage": "reconcile", "method": "judge", "prompt": "reconcile-v1", "probability": 0.9}}]})
    reader = Memory(store, Embedder(), cfg, read_only=True)
    context = await reader.context("Dmitri met Eva again", U)
    names = [section.name for section in context.sections]
    order = ["guidance", "instructions", "traces", "statements", "timeline", "contradictions", "entities", "communities",
             "outline", "excerpts"]
    assert names == [name for name in order if name in names]
    assert {"guidance", "traces", "communities", "outline", "excerpts"} <= set(names), names
    # The guidance note heads them all, its wording unchanged, inside the budget.
    assert context.sections[0].lines[0].text == GUIDANCE and context.tokens <= 4000
    kinds = {section.name: {line.kind for line in section.lines} for section in context.sections}
    assert kinds["outline"] == {"summary"} and kinds["communities"] == {"community"} and kinds["traces"] == {"trace"}
    community_sources = {line.sources[0] for line in context.section("communities").lines}
    assert community_sources <= {ids["community:A"], ids["community:B"]}
    outline_sources = {line.sources[0] for line in context.section("outline").lines}
    assert not outline_sources & community_sources
    # After forgetting c1, the community summaries are cleared and c1's summaries are gone.
    await memory.forget(Scope("u1", conversation_id="c1"))
    after = await reader.context("Dmitri met Eva again", U)
    assert after.section("communities") is None or not after.section("communities").lines
    left = await store.read("MATCH (c:Conversation)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) RETURN DISTINCT c.id AS id", {})
    assert [row["id"] for row in left] == ["c2"]
    kept = {row["x"] for row in await store.read(
        "MATCH (c:Conversation {id: 'c2'})-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) RETURN x.id AS x", {})}
    outline = after.section("outline")
    assert {line.sources[0] for line in (outline.lines if outline else ())} <= kept


# --- The composed note over every section, each line in the form its sentence names ------------
#
# The composed note: every
# sentence is true of what is rendered below it. The Traces, Contradictions, Communities and
# Outline sentences are checked here on a store that renders those sections (the review of the
# decisions track's build, 2026-11-27).

_DAY = r"\d{4}-\d{2}-\d{2}"
_STATEMENT = re.compile(rf"^(\[{_DAY}\] )?[a-z_]+( \([^)]*\))?: ")
LINE_FORMS = {
    "instructions": _STATEMENT,
    "traces": re.compile(r"^(Past run \((succeeded|outcome not recorded)\): |Warning, a similar past run failed: )"),
    "statements": _STATEMENT,
    "timeline": re.compile(rf"^\[{_DAY}(, session \d+)?(, turn \d+)?\] (user|assistant|system|tool): "),
    "contradictions": re.compile(rf"^(\[{_DAY}\] )?[a-z_]+( \([^)]*\))?: .* It disagrees with: (\[{_DAY}\] )?[a-z_]+"),
    "entities": re.compile(r"^.+? \([^)]*\)[:.]"),
    "communities": re.compile(r"^\[topic\] [^:]+: "),
    "outline": re.compile(rf"^\[({_DAY}( to {_DAY})?|undated)\] "
                          r"(conversation summary|part of a conversation|period summary|recurring): "),
    "excerpts": re.compile(rf"^\[{_DAY}(, session \d+)?(, turn \d+)?\] (user|assistant|system|tool): "),
}


def _said(text: str) -> str | None:
    found = re.match(rf"^\[({_DAY})\] ", text)
    return found.group(1) if found else None


async def test_the_composed_note_over_every_section_is_true_of_each_line(store):
    memory, _, ids = await everything(store)
    cfg = memory.config.with_values({
        "context.assemble": True, "context.token_budget": 6000, "context.guidance": True,
        "context.guidance_compose": True, "context.instructions": True, "context.entities": True,
        "context.outline": True, "context.outline_when": "always",
        "context.communities": True, "context.communities_route": "always",
        "context.traces": True, "context.statements": True, "context.contradictions": True,
    })
    facts = [row["id"] for row in await store.read(
        "MATCH (s:Statement:Fact {userId: 'u1'}) RETURN s.id AS id ORDER BY s.saidAt, id LIMIT 2", {})]
    await store.write(Q.CONTRADICTS_WRITE, {"userId": "u1", "decisions": [{"earlierId": facts[0], "laterId": facts[1], "props": {
        "id": "rc-x", "stage": "reconcile", "method": "judge", "prompt": "reconcile-v1", "probability": 0.9}}]})
    reader = Memory(store, Embedder(), cfg, read_only=True)
    context = await reader.context("Dmitri met Eva again", U)
    names = [section.name for section in context.sections]
    assert {"traces", "contradictions", "communities", "outline", "statements", "entities"} <= set(names), names
    note = context.sections[0].lines[0].text
    assert names[0] == "guidance" and note == CX.composed_note(set(names[1:]), cfg.context)
    for name, sentence in (("traces", CX.NOTE_TRACES), ("contradictions", CX.NOTE_CONTRADICTIONS),
                           ("communities", CX.NOTE_COMMUNITIES), ("outline", CX.NOTE_OUTLINE),
                           ("statements", CX.NOTE_STATEMENTS), ("entities", CX.NOTE_ENTITIES)):
        assert sentence in note, name
    for section in context.sections[1:]:
        for line in section.lines:
            assert LINE_FORMS[section.name].match(line.text), (section.name, line.text)
    # Undated where the sentence says so; the earlier statement first; statements in the order said.
    assert all(_said(line.text) is None for line in context.section("communities").lines)
    for line in context.section("contradictions").lines:
        earlier, later = line.text.split(" It disagrees with: ", 1)
        if _said(earlier) and _said(later):
            assert _said(earlier) <= _said(later), line.text
    for name in ("instructions", "statements"):
        section = context.section(name)
        dated = [_said(line.text) for line in (section.lines if section else ()) if _said(line.text)]
        assert dated == sorted(dated), name
    assert context.tokens <= 6000
