"""Candidate 12, conversation keys (ADR 0154; docs/candidates/12-conversation-scoped-entity-keys.md):
with `extract.key_scope = "conversation"` an extracted entity's key holds its conversation, and a
same-name pair in which either key has a conversation part is joined only on the judge's confident
"yes". The store-backed tests run on both backends with a scripted fake LLM; no real model is called.
`tests/test_key_scope_off_unchanged.py` shows that the default leaves everything as it was."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.keys import derived_id
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.resolve import (
    _DATA_RULE,
    JUDGE_PROPERTIES_V2,
    JUDGE_V2,
    SAME_NAME_PROPERTIES_V1,
    SAME_NAME_V1,
    holds,
    keyed_apart,
    unmerge,
)
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM, ent, node, rel, targets

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
USER_KEYS = BASE.with_values({"extract.enabled": True, "resolve.enabled": True, "resolve.judge": True})
CONV = USER_KEYS.with_values({"extract.key_scope": "conversation"})
PROPS = CONV.with_values({"extract.schema": "general", "extract.properties": True, "resolve.properties": True})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


# --- Helpers ---------------------------------------------------------------------------------------


def naming(*names: tuple[str, str] | tuple[str, str, str | None], relations: Any = ()) -> Callable[[str], str]:
    """An extract reply listing each (name, type[, description]) whose name a TARGET line holds."""
    def reply(text: str) -> str:
        body = " ".join(b for _, _, b in targets(text))
        found = [ent(*n) for n in names if n[0] in body]
        return json.dumps({"entities": found, "relations": [r for r in relations if r["source"] in body]})

    return reply


def graph(*rules: tuple[str, str, str, dict[str, Any]]) -> Callable[[str], str]:
    """A neo4j-graphrag reply: for each TARGET line holding a rule's trigger, a node."""
    def reply(text: str) -> str:
        nodes = []
        for _, _, body in targets(text):
            for trigger, label, name, props in rules:
                if trigger in body:
                    nodes.append(node(str(len(nodes)), label, name=name, **props))
        return json.dumps({"nodes": nodes, "relationships": []})

    return reply


def verdict(same: str, confidence: float) -> str:
    return json.dumps({"same": same, "confidence": confidence})


def judge(rules: list[tuple[Callable[[str], bool], str, float]] = (), default: tuple[str, float] = ("no", 0.5)
          ) -> Callable[[str], str]:
    """The judge's reply: the first rule whose test holds for the entries, else `default`."""
    def reply(content: str) -> str:
        for test, same, confidence in rules:
            if test(content):
                return verdict(same, confidence)
        return verdict(*default)

    return reply


def llm(extract: Callable[[str], str], answer: Callable[[str], str] | None = None) -> ScriptedLLM:
    """Extraction by `extract` (both paths), the judge by `answer`."""
    return ScriptedLLM(extract, by_format={"Extracted": extract, "Judgement": answer or judge()})


async def make(store: Any, cfg: MemoryConfig, model: Any, embedder: Any = None) -> Memory:
    memory = Memory(store, embedder, cfg, llm=model, clock=lambda: CLOCK)
    await memory.setup()
    return memory


async def say(memory: Memory, user: str, conversation: str, *texts: str, start: int = 0) -> list[str]:
    ids = [f"{conversation}-{start + i}" for i in range(len(texts))]
    await memory.remember(Scope(user, conversation_id=conversation), [
        {"id": m, "role": "user", "content": text, "created_at": T0 + timedelta(hours=start + i)}
        for i, (m, text) in enumerate(zip(ids, texts))])
    return ids


async def nodes(store: Any, name: str) -> list[dict[str, Any]]:
    rows = await store.read("MATCH (e:Entity {name: $name}) RETURN properties(e) AS props ORDER BY e.key", {"name": name})
    return [row["props"] for row in rows]


async def edges(store: Any) -> list[dict[str, Any]]:
    rows = await store.read("MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) RETURN a.key AS a, b.key AS b, a.id AS aid, "
                            "b.id AS bid, properties(r) AS props ORDER BY a, b", {})
    for row in rows:
        row["props"]["evidence"] = json.loads(row["props"]["evidence"]) if row["props"].get("evidence") else None
    return rows


def between(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    """The edge between the entities of keys `a` and `b`, either direction."""
    (found,) = [r for r in rows if {r["a"], r["b"]} == {a, b}]
    return found


def calls(model: ScriptedLLM) -> list[tuple[str, str]]:
    """(system message, entries) of each judge call, in order."""
    return [(c[0]["content"], c[1]["content"]) for c in model.of("Judgement")]


def entry(entries: str, label: str) -> str:
    """One entry of a judge call's user message."""
    a, _, b = entries.partition("\n\nEntry B\n")
    return a if label == "A" else "Entry B\n" + b


def key(conversation: str | None, name: str = "ana", user: str = "u1", kind: str = "person") -> str:
    return f"{user}|{kind}|{name}" + (f"|@c={conversation}" if conversation else "")


def eid(conversation: str | None, name: str = "ana") -> str:
    return derived_id("entity", key(conversation, name))


def judge_items(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in evidence if i.get("method") == "llm"]


# --- Unit: the predicate, keyed_apart, values, refusals, prompts ------------------------------------


def test_keyed_apart_reads_qualifier_parts_only():
    assert not keyed_apart({"key": key("a")}, {"key": key("b")})
    assert keyed_apart({"key": key("a") + "|date_of_birth=1990"}, {"key": key("b")})
    assert keyed_apart({"key": key(None) + "|employer=acme"}, {"key": key(None)})
    assert not keyed_apart({"key": key(None)}, {"key": key(None)}) and not keyed_apart({}, {"key": None})


def test_the_hold_needs_a_conversation_part_on_either_key():
    assert holds({"key": key("a")}, {"key": key("b")}) and holds({"key": key(None)}, {"key": key("b")})
    assert holds({"key": key("a") + "|employer=acme"}, {"key": key(None)})
    assert not holds({"key": key(None)}, {"key": key(None) + "|email=x@c=y.example"})
    assert not holds({"key": key(None)}, {"key": None})


def test_values_and_their_validation():
    config = MemoryConfig()
    assert (config.extract.key_scope, config.resolve.same_name_prompt, config.resolve.same_name_reopen) == (
        "user", "same-name-v1", 2)
    assert BASE.with_values({"resolve.same_name_prompt": None, "resolve.same_name_reopen": 0}).resolve.same_name_reopen == 0
    for bad in ({"extract.key_scope": "session"}, {"resolve.same_name_prompt": "judge-v2"},
                {"resolve.same_name_reopen": -1}, {"resolve.same_name_reopen": True}, {"resolve.same_name_reopen": 1.5}):
        with pytest.raises(ConfigError):
            BASE.with_values(bad)


async def test_flush_refuses_conversation_keys_without_the_judge(store):
    for values in ({"resolve.judge": False}, {"resolve.enabled": False, "resolve.judge": False},
                   {"resolve.enabled": False}):
        memory = await make(store, CONV.with_values(values), llm(naming(("Ana", "person"))))
        await say(memory, "u1", "a", "Ana called.")
        with pytest.raises(ConfigError, match=r"extract.key_scope = 'conversation' needs resolve.judge \(and resolve.enabled\)"):
            await memory.flush()
    assert await nodes(store, "Ana") == []  # refused before anything was written


async def test_flush_refuses_a_threshold_at_or_below_one_half(store):
    for threshold, refused in ((0.5, True), (0.3, True), (0.51, False)):
        memory = await make(store, CONV.with_values({"resolve.judge_threshold": threshold}), llm(naming(("Ana", "person"))))
        if refused:
            with pytest.raises(ConfigError, match="resolve.judge_threshold above 0.5"):
                await memory.flush()
        else:
            await memory.flush()


async def test_flush_refuses_an_ontology_property_beginning_with_at(store):
    schema = json.loads((ROOT / "src" / "neo4j_agent_memory" / "ontologies" / "general_properties.json").read_text())
    person = next(t for t in schema["node_types"] if t["label"] == "Person")
    person["properties"].append({"name": "@c", "type": "STRING", "description": "A property for the test."})
    cfg = PROPS.with_values({"extract.schema": json.dumps(schema)})
    memory = await make(store, cfg, llm(graph()))
    with pytest.raises(ConfigError, match="property names that do not begin with '@'"):
        await memory.flush()
    await make(store, cfg.with_values({"extract.key_scope": "user"}), llm(graph()))  # allowed with user keys
    await (await make(store, cfg.with_values({"extract.key_scope": "user"}), llm(graph()))).flush()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def _grams(words: list[str], n: int = 4) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# --- Keys ------------------------------------------------------------------------------------------


async def test_same_name_in_two_conversations_is_two_nodes(store):
    memory = await make(store, CONV, llm(naming(("Ana", "person"))))
    await say(memory, "u1", "a", "Ana called.")
    await memory.flush()
    await say(memory, "u1", "a", "Ana again.", start=1)  # a second window of a
    await say(memory, "u1", "b", "Ana wrote.", start=2)
    await memory.flush()
    found = await nodes(store, "Ana")
    assert [(n["key"], n["id"]) for n in found] == [(key("a"), eid("a")), (key("b"), eid("b"))]
    rows = await store.read("MATCH (m:Message)-[:MENTIONS]->(e:Entity {name: 'Ana'}) RETURN e.key AS key, "
                            "collect(m.id) AS ms ORDER BY key", {})
    assert [(r["key"], sorted(r["ms"])) for r in rows] == [(key("a"), ["a-0", "a-1"]), (key("b"), ["b-2"])]


async def test_the_user_entity_keeps_its_user_key(store):
    reply = naming(("user", "person"), ("Ana", "person"), relations=[rel("user", "Ana", "KNOWS")])
    model = llm(lambda text: reply(text.replace("I ", "user ")))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "I know Ana user.")
    await say(memory, "u1", "b", "I met Ana, said the user.", start=1)
    await memory.flush()
    assert [n["key"] for n in await nodes(store, "user")] == [key(None, "user")]
    assert all("Name: user" not in entries for _, entries in calls(model))  # on no work list, never a candidate
    assert len(calls(model)) == 1


async def test_rewriting_a_window_changes_nothing_with_conversation_keys(store):
    memory = await make(store, CONV, llm(naming(("Ana", "person"))))
    await say(memory, "u1", "a", "Ana called.")
    await say(memory, "u1", "b", "Ana wrote.", start=1)
    await memory.flush()
    before = await dump(store)
    assert await engine.reset_stage(memory, "extract", Scope("u1", conversation_id="a")) == 1
    assert (await memory.flush()).stage("extract").windows == 1
    assert await dump(store) == before


async def test_a_second_flush_writes_nothing_with_conversation_keys(store):
    model = llm(naming(("Ana", "person")), judge([(lambda c: True, "no", 0.9)]))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana called.")
    await say(memory, "u1", "b", "Ana wrote.", start=1)
    await memory.flush()
    assert len(calls(model)) == 1
    before = await dump(store)
    recording = RecordingStore(store)
    result = await Memory(recording, None, CONV, llm=model, clock=lambda: CLOCK).flush()
    assert result.stage("resolve").model_calls == 0 and len(calls(model)) == 1  # the decided pair is not asked again
    assert [call[0] for call in recording.calls if call[0] != "read"] == []
    assert await dump(store) == before


# --- The hold and the judge --------------------------------------------------------------------------


@pytest.mark.parametrize("same, confidence, status", [
    ("yes", 0.9, "confirmed"), ("no", 0.9, "rejected"), ("no", 0.5, "pending"), ("no", 0.3, "pending"),
    ("yes", 0.6, "pending")])
async def test_held_pairs_need_evidence(store, same, confidence, status):
    reply = naming(("Ana", "person", "a friend\nfrom school"))
    model = llm(reply, judge(default=(same, confidence)))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana teaches piano.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=1)
    result = await memory.flush()
    (asked,) = calls(model)
    assert asked[0] == SAME_NAME_V1.replace("{type}", "person")
    a, b = entry(asked[1], "A"), entry(asked[1], "B")
    assert "Description: a friend from school" in a  # one line a field
    assert "Ana teaches piano." in a and "bike" not in a and "Ana fixed my bike." in b and "piano" not in b
    edge = between(await edges(store), key("a"), key("b"))
    props = edge["props"]
    item = {"method": "llm", "answer": same, "confidence": confidence, "sources": {eid("a"): 1, eid("b"): 1}}
    assert props["status"] == status and props["confidence"] == 1.0
    assert props["evidence"] == [{"method": "exact", "score": 1.0}, item]
    if status == "confirmed":
        assert (props["method"], props["reviewedBy"]) == ("llm", "judge") and props["mergedAt"] is not None
    elif status == "rejected":
        assert (props["method"], props["reviewedBy"]) == ("llm", "judge")
    else:
        assert props.get("reviewedBy") is None
    report = result.stage("resolve").written
    assert report["same_name_pairs"] == 1 and report[f"same_name_{ {'confirmed': 'merged'}.get(status, status)}"] == 1
    await memory.flush()
    assert len(calls(model)) == 1  # nothing new: not asked again


async def test_an_explicit_entity_is_held_too(store):
    rules = [(lambda c: "piano" in c, "no", 0.9), (lambda c: "bike" in c, "yes", 0.9)]
    model = llm(naming(("Ana", "person")), judge(rules))
    memory = await make(store, CONV, model)
    explicit = await memory.long_term.add_entity(Scope("u1"), "Ana", "person", description="my sister")
    assert explicit.id == eid(None)
    await say(memory, "u1", "a", "Ana teaches piano.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=1)
    await memory.flush()
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert sorted(found) == [key(None), key("a"), key("b")]
    # Each conversation's Ana was put to the judge against the explicit entity.
    assert len([e for _, e in calls(model) if "Description: my sister" in e and "piano" in e]) == 1
    assert len([e for _, e in calls(model) if "Description: my sister" in e and "bike" in e]) == 1
    assert found[key("b")]["mergedInto"] == eid(None)  # the explicit entity survives (ADR 0082)
    assert found[key("a")].get("mergedInto") is None and found[key(None)].get("mergedInto") is None
    assert between(await edges(store), key(None), key("a"))["props"]["status"] == "rejected"
    again = await memory.long_term.add_entity(Scope("u1"), "Ana", "person", description="my older sister")
    assert again.id == eid(None)
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert found[key(None)]["description"] == "my older sister" and found[key("a")].get("description") is None


async def test_an_alias_does_not_bridge(store):
    """Sam Carter of conversation a joins an entity named otherwise; Sam Carter of b then finds that
    entity by its Alias node and is held, not merged as exact."""
    model = llm(naming(("Sam Carter", "person")), judge([(lambda c: "football" in entry(c, "A"), "yes", 0.9)]))
    memory = await make(store, CONV, model)
    await memory.long_term.add_entity(Scope("u1"), "Samuel Carter", "person", description="plays football")
    await say(memory, "u1", "a", "Sam Carter plays football.")
    await memory.flush()
    (first,) = calls(model)
    assert first[0] == JUDGE_V2.replace("{type}", "person")  # different names: the judge in force
    assert (await nodes(store, "Sam Carter"))[0]["mergedInto"] == eid(None, "samuel carter")
    assert await store.read("MATCH (a:Alias {norm: 'sam carter'}) RETURN a.entityId AS id", {}) == [
        {"id": eid(None, "samuel carter")}]
    await say(memory, "u1", "b", "Sam Carter moved to Leeds.", start=1)
    await memory.flush()
    second = calls(model)[1]
    assert second[0] == SAME_NAME_V1.replace("{type}", "person")
    assert "Name: Samuel Carter" in second[1]
    assert (await nodes(store, "Sam Carter"))[1].get("mergedInto") is None  # pending, apart


async def test_every_held_candidate_is_tried_up_to_the_bound(store, tmp_path):
    from test_write_resolve import fresh

    order = sorted("bcd", key=lambda c: eid(c))  # mentionCount ties (1 each): by id
    rejected, joined = order[:2], order[2]

    def rule(content: str) -> bool:
        return f"Ana in {joined}." in content

    for bound, expected in ((25, 3), (2, 2)):
        async with fresh(store, tmp_path, f"bound-{bound}") as target:
            model = llm(naming(("Ana", "person")), judge([(rule, "yes", 0.9),
                                                          (lambda c: True, "no", 0.9)]))
            memory = await make(target, CONV.with_values({"resolve.candidates": bound}), model)
            for i, c in enumerate("abcd"):
                await say(memory, "u1", c, f"Ana in {c}.", start=i)
            await memory.flush()
            mine = [entries for _, entries in calls(model) if "Ana in a." in entry(entries, "A")]
            assert len(mine) == expected
            assert [f"Ana in {c}." in entry(e, "B") for c, e in zip(order, mine)] == [True] * expected
            merged = (await nodes(target, "Ana"))
            if bound == 25:
                assert {n["key"]: n.get("mergedInto") for n in merged}[key("a")] in (eid(joined), None)
                assert any(n.get("mergedInto") for n in merged)
    async with fresh(store, tmp_path, "apart") as target:
        model = llm(naming(("Ana", "person")))  # every pair left pending
        memory = await make(target, CONV, model)
        for i, c in enumerate("abcd"):
            await say(memory, "u1", c, f"Ana in {c}.", start=i)
        await memory.flush()
        assert len(calls(model)) == 6  # k(k-1)/2


async def test_the_best_non_held_candidate_is_acted_on_after_the_loop(store, tmp_path):
    from test_write_resolve import fresh

    names = naming(("Ana Silva", "person"), ("Ana Silvia", "person"))
    for merge in (False, True):
        async with fresh(store, tmp_path, f"after-{merge}") as target:
            both = (lambda c: c.count("Name: Ana Silva\n") == 2)
            model = llm(names, judge([(both, "yes" if merge else "no", 0.9 if merge else 0.5)]))
            memory = await make(target, CONV, model)
            await say(memory, "u1", "a", "Ana Silva called.")
            await say(memory, "u1", "b", "Ana Silva wrote.", start=1)
            await say(memory, "u1", "c", "Ana Silvia phoned.", start=2)
            await memory.flush()
            asked = calls(model)
            first = asked[0]
            assert first[0] == SAME_NAME_V1.replace("{type}", "person") and "Ana Silva called." in entry(first[1], "A")
            second = asked[1]
            if merge:  # the examination ended at the merge; Ana Silvia is judged when examined herself
                assert "Name: Ana Silvia" in entry(second[1], "A")
            else:  # the different-name candidate, by today's table: the judge in force
                assert second[0] == JUDGE_V2.replace("{type}", "person")
                assert "Ana Silva called." in entry(second[1], "A") and "Name: Ana Silvia" in entry(second[1], "B")


# --- Re-opening -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("properties", [False, True])
async def test_a_pending_pair_reopens_on_new_evidence(store, properties):
    if properties:
        model = llm(graph(("Ana", "Person", "Ana", {})))
        cfg = PROPS
    else:
        model = llm(naming(("Ana", "person")))
        cfg = CONV
    memory = await make(store, cfg, model)
    await say(memory, "u1", "a", "Ana teaches piano.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=1)
    await memory.flush()
    assert len(calls(model)) == 1
    edge = between(await edges(store), key("a"), key("b"))
    assert (edge["a"], edge["b"]) == (key("a"), key("b"))  # stored from a to b
    await memory.flush()
    assert len(calls(model)) == 1  # nothing new
    await say(memory, "u1", "b", "Ana also sings.", start=2)  # new evidence for b, examined from b's side
    report = (await memory.flush()).stage("resolve").written
    assert len(calls(model)) == 2 and report["same_name_reopened"] == 1
    assert "Ana also sings." in calls(model)[1][1]
    evidence = between(await edges(store), key("a"), key("b"))["props"]["evidence"]
    items = judge_items(evidence)
    assert [i["sources"] for i in items] == [{eid("a"): 1, eid("b"): 1}, {eid("a"): 1, eid("b"): 2}]
    assert evidence[0] == items[0] and evidence[-1] == items[1]  # the first carried forward, the new one last
    await say(memory, "u1", "a", "Ana moved.", start=3)
    await memory.flush()
    assert len(calls(model)) == 3  # the second re-ask: 1 + same_name_reopen verdicts in all
    await say(memory, "u1", "a", "Ana is back.", start=4)
    await memory.flush()
    assert len(calls(model)) == 3  # the allowance is spent
    assert len(judge_items(between(await edges(store), key("a"), key("b"))["props"]["evidence"])) == 3


async def test_a_rejected_pair_is_never_asked_again(store):
    model = llm(naming(("Ana", "person")), judge(default=("no", 0.95)))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana teaches piano.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=1)
    await memory.flush()
    await say(memory, "u1", "b", "Ana also sings.", start=2)
    await memory.flush()
    assert len(calls(model)) == 1


async def test_no_confident_no_on_thin_evidence_leaves_the_pair_pending_and_reopenable(store):
    model = llm(naming(("Sam", "person")), judge([(lambda c: "party" in c and "coming over" in c, "yes", 0.9)]))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Sam is coming over on Friday.")
    await say(memory, "u1", "b", "Sam's birthday is next week.", start=1)
    await memory.flush()
    assert between(await edges(store), key("a", "sam"), key("b", "sam"))["props"]["status"] == "pending"
    await say(memory, "u1", "b", "Sam's birthday party is on Friday.", start=2)
    await memory.flush()
    assert len(calls(model)) == 2
    assert between(await edges(store), key("a", "sam"), key("b", "sam"))["props"]["status"] == "confirmed"


@pytest.mark.parametrize("first", ["b", "a"])
async def test_reopening_across_a_merge(store, first):
    """A (conversation a) and B (b) are pending with the allowance spent; C (c) then joins A. With
    `mentionCount` pinned, C's examination meets B first (B has more mentions) or A first. Either way
    C and B are a new pair, judged once with a fresh allowance, and the old edge stays on the tombstone A."""
    def joined(content: str) -> bool:
        return "Ana in c" in content and "Ana in a" in content and "Ana in b" not in content

    model = llm(naming(("Ana", "person")), judge([(joined, "yes", 0.9)]))
    memory = await make(store, CONV.with_values({"resolve.same_name_reopen": 0}), model)
    more, fewer = ("b", "a") if first == "b" else ("a", "b")
    await say(memory, "u1", more, f"Ana in {more}.", f"Ana in {more} again.")
    await say(memory, "u1", fewer, f"Ana in {fewer}.", start=2)
    await memory.flush()
    assert len(calls(model)) == 1
    await say(memory, "u1", "b", "Ana in b, later.", start=3)
    await memory.flush()
    assert len(calls(model)) == 1  # the allowance (one verdict) is spent
    await say(memory, "u1", "c", "Ana in c.", "Ana in c again.", "Ana in c once more.", start=4)  # C survives
    await memory.flush()
    examined = [e for _, e in calls(model)[1:]]
    assert all("Ana in c." in entry(e, "A") for e in examined)
    if first == "b":  # B, then A, which merges
        assert len(examined) == 2 and "Ana in b." in entry(examined[0], "B") and "Ana in a." in entry(examined[1], "B")
    else:  # A merges at once; the loop ends before B
        assert len(examined) == 1 and "Ana in a." in entry(examined[0], "B")
        assert not any({e["aid"], e["bid"]} == {eid("b"), eid("c")} for e in await edges(store))
        await say(memory, "u1", "b", "Ana in b once more.", start=7)
        await memory.flush()
        assert len(calls(model)) == 3 and "Name: Ana" in calls(model)[2][1]
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert found[key("a")]["mergedInto"] == eid("c") and found[key("b")].get("mergedInto") is None
    rows = await edges(store)
    new = between(rows, key("b"), key("c"))
    assert new["props"]["status"] == "pending" and len(judge_items(new["props"]["evidence"])) == 1  # a new pair
    old = between(rows, key("a"), key("b"))  # the old edge stays on the tombstone
    assert old["props"]["status"] == "pending" and len(judge_items(old["props"]["evidence"])) == 1


async def test_deleting_and_adding_a_source_message_restores_the_count_without_a_re_ask(store):
    """As built (the specification is silent): `delete_message` lowers an entity's source count; one
    message added afterwards brings it back to the recorded count, which is not more, so the pending
    pair is not asked again until a further message."""
    model = llm(naming(("Ana", "person")))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana teaches piano.", "Ana plays in a band.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=2)
    await memory.flush()
    assert judge_items(between(await edges(store), key("a"), key("b"))["props"]["evidence"])[0]["sources"] == {
        eid("a"): 2, eid("b"): 1}
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="a"), "a-1")
    await say(memory, "u1", "a", "Ana sings.", start=3)
    await memory.flush()
    assert len(calls(model)) == 1  # back to 2, not above the recorded 2
    await say(memory, "u1", "a", "Ana dances.", start=4)
    await memory.flush()
    assert len(calls(model)) == 2


# --- Properties --------------------------------------------------------------------------------------------


async def test_unique_agreement_goes_to_the_judge(store):
    reply = graph(("Ana mail", "Person", "Ana Smith", {"email": "ana@example.com"}),
                  ("Bea one", "Person", "Bea Jones", {"email": "bea@one.example"}),
                  ("Bea two", "Person", "Bea Jones", {"email": "bea@two.example"}),
                  ("Cal 1980", "Person", "Cal Brown", {"date_of_birth": "1980-01-01"}),
                  ("Cal 1991", "Person", "Cal Brown", {"date_of_birth": "1991-02-02"}),
                  ("Dee", "Person", "Dee White", {"date_of_birth": "1975-03-03", "employer": "Acme"}))
    model = llm(reply)
    cfg = PROPS.with_values({"resolve.identifying": ["date_of_birth", "employer"]})
    memory = await make(store, cfg, model)
    await say(memory, "u1", "a", "Ana mail here.", "Bea one here.", "Cal 1980 here.", "Dee here.")
    await say(memory, "u1", "b", "Ana mail again.", "Bea two here.", "Cal 1991 here.", "Dee again.", start=4)
    result = await memory.flush()
    by_name = {re.search(r"Name: (.*)", entries).group(1): (system, entries) for system, entries in calls(model)}
    assert sorted(by_name) == ["Ana Smith", "Bea Jones", "Dee White"]  # Cal Brown: blocked, no call
    system, entries = by_name["Ana Smith"]
    assert system == SAME_NAME_PROPERTIES_V1.replace("{type}", "person")
    assert entries.count("Known details:\n- email: ana@example.com") == 2
    assert entry(by_name["Bea Jones"][1], "A").split("Known details:\n")[1].startswith("- email:")
    assert entry(by_name["Bea Jones"][1], "B").split("Known details:\n")[1].startswith("- email:")
    assert "merges" not in result.stage("resolve").written and result.stage("resolve").written["blocked_by_conflict"] == 1
    await memory.flush()
    assert len(calls(model)) == 3  # a judged pending pair with a unique agreement is not re-asked


async def test_a_unique_value_split_within_one_conversation_reaches_the_judge_with_both_values(store):
    reply = graph(("one.example", "Person", "Ana Smith", {"email": "ana@one.example"}),
                  ("two.example", "Person", "Ana Smith", {"email": "ana@two.example"}))
    model = llm(reply)
    memory = await make(store, PROPS, model)
    await say(memory, "u1", "a", "Ana Smith wrote from ana@one.example.")
    await memory.flush()
    await say(memory, "u1", "a", "Ana Smith wrote from ana@two.example.", start=1)
    result = await memory.flush()
    split = key("a", "ana smith") + "|email=ana@two.example"
    assert [n["key"] for n in await nodes(store, "Ana Smith")] == [key("a", "ana smith"), split]
    assert result.stage("extract").written["split_on_conflict"] == 1
    (asked,) = calls(model)
    assert asked[0] == SAME_NAME_PROPERTIES_V1.replace("{type}", "person")
    a, b = entry(asked[1], "A"), entry(asked[1], "B")
    shown = {a.split("Known details:\n")[1].splitlines()[0], b.split("Known details:\n")[1].splitlines()[0]}
    assert {line.split(" (said")[0] for line in shown} == {"- email: ana@one.example", "- email: ana@two.example"}
    assert between(await edges(store), key("a", "ana smith"), split)["props"]["status"] == "pending"


async def test_properties_within_one_conversation(store):
    reply = graph(("1980", "Person", "John Smith", {"date_of_birth": "1980-01-01"}),
                  ("1991", "Person", "John Smith", {"date_of_birth": "1991-02-02"}))
    model = llm(reply)
    memory = await make(store, PROPS, model)
    await say(memory, "u1", "a", "John Smith, born 1980.")
    await memory.flush()
    await say(memory, "u1", "a", "John Smith, born 1991.", start=1)
    result = await memory.flush()
    found = [n["key"] for n in await nodes(store, "John Smith")]
    split = key("a", "john smith") + "|date_of_birth=1991-02-02"
    assert found == [key("a", "john smith"), split]
    assert keyed_apart({"key": split}, {"key": found[0]}) and holds({"key": split}, {"key": found[0]})
    # Held, with the conflicting facts still there: blocked as today, never merged.
    assert result.stage("resolve").written["blocked_by_conflict"] == 1 and calls(model) == []


# --- Work lists and excerpts ---------------------------------------------------------------------------------


async def test_unattributed_entities_are_examined_and_shown(store):
    model = llm(naming(("New York City", "location")))
    model.by_format["Extracted"] = lambda text: json.dumps({"entities": [ent("New York City", "location")],
                                                            "relations": []})
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "We went up the ESB in NYC.")
    await say(memory, "u1", "b", "Back in NYC for a show.", start=1)
    await memory.flush()
    (asked,) = calls(model)
    assert "We went up the ESB in NYC." in entry(asked[1], "A") and "Back in NYC for a show." in entry(asked[1], "B")
    assert await store.read("MATCH (:Message)-[r:MENTIONS]->() RETURN count(r) AS n", {}) == [{"n": 0}]
    # run_stage reads the work list over EXTRACTED_FROM too.
    await say(memory, "u1", "c", "NYC again.", start=2)
    scope = Scope("u1", conversation_id="c")
    await engine.run_stage(memory, "extract", scope, ["c-2"])
    await engine.run_stage(memory, "resolve", scope, ["c-2"])
    assert [entries for _, entries in calls(model) if "NYC again." in entry(entries, "A")]


# --- Structure -------------------------------------------------------------------------------------------


async def test_the_hold_is_not_lifted_by_structure(store):
    import asyncio

    from neo4j_agent_memory.write import analyse
    from neo4j_agent_memory.write.entity_structure import write_neighbourhoods
    from neo4j_agent_memory.write.resolve_structure import ResolveStructureStep

    model = llm(naming(("Ana", "person")))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana in a.")
    await say(memory, "u1", "b", "Ana in b.", start=1)
    await say(memory, "u1", "c", "Ana in c.", start=2)
    await memory.flush()
    assert len(calls(model)) == 3
    # The pair a-c loses its judge's verdict, as an open review edge written while the judge was off would have none.
    await store.write("MATCH (a:Entity {id: $a})-[r:SAME_AS]-(c:Entity {id: $c}) SET r.evidence = '[]'",
                      {"a": eid("a"), "c": eid("c")})
    cfg = CONV.with_values({"resolve.structure": True, "resolve.structure_merge": 0.5})
    structured = Memory(store, None, cfg, llm=model, clock=lambda: CLOCK)
    same = [1.0, 0.0, 0.0, 0.0]
    await write_neighbourhoods(structured, "u1", {eid(c): same for c in "abc"})
    step = ResolveStructureStep(structured)
    run = runner.StageRun(structured, step, asyncio.Semaphore(1))
    await step.run(run, analyse.AfterPass())
    assert all(n.get("mergedInto") is None for n in await nodes(store, "Ana"))  # structure never merges a held pair
    asked = calls(model)[3:]
    assert len(asked) == 1 and asked[0][0] == SAME_NAME_V1.replace("{type}", "person")  # only the unjudged pair


# --- forget, switching, unmerge, readers ------------------------------------------------------------------


async def test_forget_then_reingest_meets_the_orphan(store):
    model = llm(naming(("Ana", "person", "teaches piano"), ("Ana!", "person", "fixes bikes")))
    model.by_format["Extracted"] = lambda text: json.dumps({"entities": [ent(
        "Ana", "person", "teaches piano" if "piano" in text else "fixes bikes" if "bike" in text else None)],
        "relations": []}) if "Ana" in text else json.dumps({"entities": [], "relations": []})
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana teaches piano.")
    await say(memory, "u1", "b", "Ana fixed my bike.", start=1)
    await memory.flush()
    await memory.forget(Scope("u1", conversation_id="a"))
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert found[key("a")]["mentionCount"] == 0 and found[key("a")]["description"] == "teaches piano"
    await say(memory, "u1", "c", "Ana sent a card.", start=2)
    await memory.flush()
    orphan = [entries for _, entries in calls(model) if "Description: teaches piano" in entries]
    block = entry(orphan[-1], "A") if "teaches piano" in entry(orphan[-1], "A") else entry(orphan[-1], "B")
    assert block.endswith("Mentioned in:")  # a description and no excerpts
    await say(memory, "u1", "a", "Ana fixed my bike again.", start=3)  # conversation a re-used
    await memory.flush()
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert len(found) == 3 and found[key("a")]["description"] == "teaches piano"  # the first description kept
    await memory.forget(Scope("u1"))
    assert await nodes(store, "Ana") == []


async def test_switching_key_scope_both_ways(store, tmp_path):
    from test_write_resolve import fresh

    async with fresh(store, tmp_path, "to-conversation") as target:
        model = llm(naming(("Ana", "person")))
        await say(memory := await make(target, USER_KEYS, model), "u1", "a", "Ana in a.")
        await memory.flush()
        switched = await make(target, CONV, model)
        await say(switched, "u1", "b", "Ana in b.", start=1)
        await switched.flush()
        assert [n["key"] for n in await nodes(target, "Ana")] == [key(None), key("b")]
        (asked,) = calls(model)
        assert asked[0] == SAME_NAME_V1.replace("{type}", "person")
    async with fresh(store, tmp_path, "to-user") as target:
        model = llm(naming(("Ana", "person", "a friend")))
        conv = await make(target, CONV, model)
        await say(conv, "u1", "a", "Ana in a.")
        await say(conv, "u1", "b", "Ana in b.", start=1)
        await conv.flush()
        await conv.forget(Scope("u1", conversation_id="a"))  # Ana of a is an orphan
        back = await make(target, USER_KEYS.with_values({"resolve.judge": False}), model)  # allowed with user keys
        await say(back, "u1", "c", "Ana in c.", start=2)
        await back.flush()
        assert [n["key"] for n in await nodes(target, "Ana")] == [key(None), key("a"), key("b")]
        rows = await edges(target)
        assert between(rows, key(None), key("a"))["props"]["status"] == "pending"
        assert between(rows, key(None), key("b"))["props"]["status"] == "pending"
        assert len(calls(model)) == 1  # the judge off: left pending, no call
        judged = await make(target, USER_KEYS, model)
        await target.write("MATCH (:Entity)-[r:SAME_AS]-(:Entity {key: $k}) DELETE r", {"k": key(None)})
        await say(judged, "u1", "c", "Ana in c again.", start=3)
        await judged.flush()
        orphan = [e for _, e in calls(model)[1:] if "Ana in a." not in e and "Ana in c" in e and "Ana in b." not in e]
        assert orphan and entry(orphan[0], "B").endswith("Mentioned in:")


async def test_unmerge_of_a_same_name_merge_is_partial(store):
    reply = naming(("Ana", "person"), ("Lisbon", "location"), relations=[rel("Ana", "Lisbon", "LIVES_IN")])
    model = llm(reply, judge(default=("yes", 0.9)))
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Ana called.")
    await say(memory, "u1", "b", "Ana wrote.", "Ana wrote again.", start=1)  # more mentions: b survives
    await memory.flush()
    found = {n["key"]: n for n in await nodes(store, "Ana")}
    assert found[key("a")]["mergedInto"] == eid("b")
    await say(memory, "u1", "a", "Ana lives in Lisbon now.", start=3)
    await memory.flush()
    lives = "MATCH (e:Entity)-[:LIVES_IN]->(:Entity {name: 'Lisbon'}) RETURN e.id AS id"
    assert await store.read(lives, {}) == [{"id": eid("b")}]
    await unmerge(memory, Scope("u1"), eid("a"))
    assert (await nodes(store, "Ana"))[0].get("mergedInto") is None
    assert between(await edges(store), key("a"), key("b"))["props"]["status"] == "rejected"
    assert await store.read(lives, {}) == [{"id": eid("b")}]  # the stated limit: it stays on the survivor


async def test_readers_with_two_same_name_entities(store):
    describe = {"football": "plays football", "Leeds": "lives in Leeds"}
    model = llm(naming(("Sam Carter", "person")))
    model.by_format["Extracted"] = lambda text: json.dumps({"entities": [ent(
        "Sam Carter", "person", next((d for k, d in describe.items() if k in text), None))], "relations": []})
    memory = await make(store, CONV, model)
    await say(memory, "u1", "a", "Sam Carter plays football.")
    await say(memory, "u1", "b", "Sam Carter moved to Leeds.", start=1)
    await memory.flush()
    read = BASE.with_values({"context.assemble": True, "context.entities": True, "context.entity_leg": True,
                             "context.anchor_names": True})
    reader = Memory(store, None, read, read_only=True)
    context = await reader.context("What does Sam Carter do?", Scope("u1"))
    assert "Sam Carter (person): plays football" in context.text and "Sam Carter (person): lives in Leeds" in context.text
    assert "Sam Carter plays football." in context.text and "Sam Carter moved to Leeds." in context.text
    oldest = await memory.long_term.get_entity_by_name(Scope("u1"), "Sam Carter")
    assert oldest is not None and oldest.id in (eid("a", "sam carter"), eid("b", "sam carter"))
    joined = llm(naming(("Sam Carter", "person")), judge(default=("yes", 0.9)))
    await say(memory, "u1", "b", "Sam Carter again.", start=2)  # new evidence: the pending pair is asked again
    await (await make(store, CONV, joined)).flush()
    context = await reader.context("What does Sam Carter do?", Scope("u1"))
    assert context.text.count("Sam Carter (person") == 1


# --- The owner's decision Q1 of 2026-12-01: the same words are held too -----------------------------------


class Close:
    """The two names of a pair near each other (cosine 0.999), every other text far from both."""

    def __init__(self, a: str, b: str) -> None:
        import math

        self.table = {a: axis(0), b: [0.999, math.sqrt(1 - 0.999 ** 2)] + [0.0] * (DIM - 2)}

    def embed_query(self, text: str) -> list[float]:
        return self.table.get(text, axis(DIM - 1))


SAME_WORDS = [("María López", "Maria Lopez", "maría lópez", "maria lopez"),
              ("Carter Sam", "Sam Carter", "carter sam", "sam carter")]


@pytest.mark.parametrize("first, second, first_norm, second_norm", SAME_WORDS)
@pytest.mark.parametrize("cfg, same, confidence", [(CONV, "yes", 0.9), (CONV, "no", 0.5), (USER_KEYS, None, None)],
                         ids=["conversation-yes", "conversation-unsure", "user-keys"])
async def test_names_with_the_same_words_are_held(store, first, second, first_norm, second_norm, cfg, same, confidence):
    model = llm(naming((first, "person"), (second, "person")), judge(default=(same or "no", confidence or 0.5)))
    memory = await make(store, cfg, model, embedder=Close(first, second))
    await say(memory, "u1", "a", f"{first} called.")
    await say(memory, "u1", "b", f"{second} wrote.", start=1)
    result = await memory.flush()
    rows = await edges(store)
    if cfg is USER_KEYS:  # as today: merged by the resolver on the same-words rule, no judge
        assert calls(model) == [] and len(rows) == 1
        assert (rows[0]["props"]["status"], rows[0]["props"]["reviewedBy"]) == ("confirmed", "resolver")
        return
    (asked,) = calls(model)
    assert asked[0] == SAME_NAME_V1.replace("{type}", "person")
    assert "Entries A and B have the same name, or the same name written differently, and the same type." in asked[0]
    edge = between(rows, key("a", first_norm), key("b", second_norm))
    assert result.stage("resolve").written["same_name_pairs"] == 1
    if same == "yes":
        assert (edge["props"]["status"], edge["props"]["reviewedBy"], edge["props"]["method"]) == (
            "confirmed", "judge", "llm")
        assert judge_items(edge["props"]["evidence"])[0]["sources"] == {eid("a", first_norm): 1, eid("b", second_norm): 1}
    else:
        assert edge["props"]["status"] == "pending"
        found = [*await nodes(store, first), *await nodes(store, second)]
        assert len(found) == 2 and all(n.get("mergedInto") is None for n in found)


async def test_a_pending_verdict_without_counts_is_asked_again_once_the_pair_is_held(store):
    """A pair the judge in force left pending before it was held (its item has no counts) becomes held
    through an Alias node: it is asked again once, with the same-name prompt, and the re-ask records counts."""
    model = llm(naming(("Sam Carter", "person")))
    memory = await make(store, CONV, model)
    explicit = await memory.long_term.add_entity(Scope("u1"), "Samuel Carter", "person", description="a neighbour")
    await say(memory, "u1", "a", "Sam Carter called.")
    await memory.flush()
    (first,) = calls(model)
    assert first[0] == JUDGE_V2.replace("{type}", "person")  # different names: not held
    edge = between(await edges(store), key("a", "sam carter"), key(None, "samuel carter"))
    assert edge["props"]["status"] == "pending" and "sources" not in judge_items(edge["props"]["evidence"])[0]
    await store.write("MATCH (e:Entity {id: $id}) MERGE (a:Alias {norm: 'sam carter', entityId: e.id}) "
                      "SET a.userId = e.userId MERGE (a)-[:ALIAS_OF]->(e)", {"id": explicit.id})  # as NAMS writes one
    await say(memory, "u1", "a", "Sam Carter again.", start=1)
    report = (await memory.flush()).stage("resolve").written
    assert len(calls(model)) == 2 and calls(model)[1][0] == SAME_NAME_V1.replace("{type}", "person")
    assert report["same_name_reopened"] == 1
    items = judge_items(between(await edges(store), key("a", "sam carter"), key(None, "samuel carter"))["props"]["evidence"])
    assert len(items) == 2 and "sources" not in items[0]
    assert items[1]["sources"] == {eid("a", "sam carter"): 2, explicit.id: 0}
    await memory.flush()
    assert len(calls(model)) == 2  # nothing new since the counts were recorded
