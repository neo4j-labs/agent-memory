"""Retention (ADR 0113): the `retention` step of `flush()`, its pure state function, the way back,
the audit and undo, the retrieval record and `forget`. Not `Memory.forget`'s deletion: the step
demotes and archives, and deletes nothing. No model is called anywhere here."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from graph_seed import CONFIG, RecordingStore
from neo4j_agent_memory import ConfigError, FlushResult, Memory, ProcessingError, ReadOnlyError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import retention as W

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)  # every test's clock
LAST = datetime(2026, 1, 1, tzinfo=timezone.utc)  # the user's latest message: the history's reference
AGE = {"retention.enabled": True, "retention.by_age": True}
REL = {"retention.enabled": True, "retention.by_relevance": True, "context.statements": True}


def days(n: float) -> datetime:
    return LAST - timedelta(days=n)


def memory_of(store, values=None, **kwargs) -> Memory:
    return Memory(store, config=CONFIG.with_values(values or {}), clock=lambda: NOW, **kwargs)


async def message(memory, user, text, at, *, conversation=None, role="user", mid=None) -> str:
    scope = Scope(user, conversation_id=conversation or f"c-{user}")
    row = {"role": role, "content": text, "created_at": at, **({"id": mid} if mid else {})}
    return (await memory.remember(scope, [row]))[0].id


async def statement(memory, user, text, at, *, source=None, conversation=None, kind=None, label="Fact",
                    denial=None, subject=None, predicate=None, obj=None, origin=None) -> str:
    """A statement of `user` as a write stage would leave it: EXTRACTED_FROM `source` when given."""
    scope = Scope(user, conversation_id=conversation or f"c-{user}")
    if label == "Preference":
        stored = await memory.long_term.add_preference(scope, "general", text)
    else:
        stored = await memory.long_term.add_fact(scope, subject or "the user", predicate or "said", obj or text)
    props = {"text": text, "saidAt": at}
    if kind is not None:
        props["kind"] = kind
    if denial is not None:
        props["denial"] = denial
    if origin is not None:
        props["origin"] = origin
    await memory.store.write("MATCH (s:Statement {id: $id}) SET s += $props", {"id": stored.id, "props": props})
    if source:
        await memory.store.write("MATCH (s:Statement {id: $s}), (m:Message {id: $m}) MERGE (s)-[:EXTRACTED_FROM]->(m)",
                                 {"s": stored.id, "m": source})
    return stored.id


async def supersede(memory, earlier, later) -> None:
    await memory.store.write("MATCH (a:Statement {id: $a}), (b:Statement {id: $b}) CREATE (a)-[r:SUPERSEDED_BY]->(b) "
                             "SET r.closed = true", {"a": earlier, "b": later})


async def observation(memory, user, oid, end, *, conversation=None, content="summary") -> str:
    conversation = conversation or f"c-{user}"
    await memory.store.write("MATCH (c:Conversation {id: $c}) CREATE (c)-[:HAS_OBSERVATION]->(:Observation "
                             "{id: $id, conversationId: $c, endTime: $t, content: $content, startIndex: 0, endIndex: 1})",
                             {"c": conversation, "id": oid, "t": end, "content": content})
    return oid


async def reflection(memory, user, rid, sources, *, conversation=None) -> None:
    conversation = conversation or f"c-{user}"
    await memory.store.write("MATCH (c:Conversation {id: $c}) CREATE (c)-[:HAS_REFLECTION]->(:Reflection "
                             "{id: $id, conversationId: $c, sourceObsIds: $src, content: 'reflection'})",
                             {"c": conversation, "id": rid, "src": list(sources)})


async def states(store, user="u1") -> dict[str, tuple]:
    rows = await store.read(
        "MATCH (n) WHERE (n:Message OR n:Statement) AND n.userId = $u AND n.retention IS NOT NULL "
        "RETURN n.id AS id, n.retention AS state, n.retentionReason AS reason UNION "
        "MATCH (c:Conversation)-[:HAS_OBSERVATION]->(n:Observation) WHERE c.userId = $u AND n.retention IS NOT NULL "
        "RETURN n.id AS id, n.retention AS state, n.retentionReason AS reason", {"u": user})
    return {row["id"]: (row["state"], row["reason"]) for row in rows}


def report(result: FlushResult):
    return next(r for r in result.stages if r.stage == "retention")


# --- The pure state function --------------------------------------------------------------------


def _cfg(**values):
    return CONFIG.with_values({"retention." + k: v for k, v in values.items()}).retention


def _item(i, kind="message", own=None, **kw):
    return W.Item(i, kind, own, **kw)


def test_states_boundaries_severity_and_kept():
    config = _cfg(enabled=True, by_age=True)
    items = {"a": _item("a", own=days(365)), "b": _item("b", own=days(365) + timedelta(seconds=1)),
             "c": _item("c", own=days(90)), "d": _item("d", own=days(90) + timedelta(seconds=1)),
             "k": _item("k", own=days(900), kept=True), "x": _item("x", own=days(900), subject=False),
             "n": _item("n", own=None)}
    out = W.states(W.Inputs(LAST, items), config)
    assert out["a"].state == "archived" and out["a"].reason == "age" and out["a"].policy == "age"
    assert out["b"].state == "demoted"
    assert out["c"].state == "demoted" and out["d"].state is None
    assert out["k"].state == "kept" and out["x"].state is None and out["n"].state is None


def test_states_first_reason_and_most_severe():
    config = _cfg(enabled=True, by_age=True, by_relevance=True, relevance_rules=("superseded",),
                  relevance_min_age_days=0)
    items = {"s": _item("s", "statement", days(400), key=("fact", "a", False)),
             "t": _item("t", "statement", days(1), key=("fact", "b", False))}
    out = W.states(W.Inputs(LAST, items, successors={"s": [("t", days(1))]}), config)
    # age archives it too; covered:superseded comes first in A2's order
    assert (out["s"].state, out["s"].reason, out["s"].policy) == ("archived", "covered:superseded", "relevance")
    assert out["t"].state is None


def test_cover_chain_needs_a_valid_successor():
    """R2: s1 replaced by s2, s2 archived by age: s1 is not covered; with s3 replacing s2, both are."""
    config = _cfg(enabled=True, by_age=True, by_relevance=True, relevance_rules=("superseded", "covered_message"),
                  relevance_min_age_days=0, demote_after_days=500, archive_after_days=600)
    m = _item("m", own=days(10))
    s1 = _item("s1", "statement", days(10), key=("fact", "v1", False))
    s2 = _item("s2", "statement", days(700), key=("fact", "v2", False))  # old enough to be archived by age
    inputs = W.Inputs(LAST, {"m": m, "s1": s1, "s2": s2}, sources={"s1": ["m"]}, successors={"s1": [("s2", days(5))]})
    out = W.states(inputs, config)
    assert out["s2"].state == "archived" and out["s2"].reason == "age"
    assert out["s1"].state is None  # its only cover is archived by age: it stays in retrieval
    assert out["m"].reason == "covered:statements"  # so its turn is covered by s1 itself
    s3 = _item("s3", "statement", days(1), key=("fact", "v3", False))
    inputs = W.Inputs(LAST, {"m": m, "s1": s1, "s2": s2, "s3": s3}, sources={"s1": ["m"]},
                      successors={"s1": [("s2", days(5))], "s2": [("s3", days(1))]})
    out = W.states(inputs, config)
    assert out["s1"].reason == "covered:superseded" and out["s2"].reason == "covered:superseded"
    assert out["m"].reason == "covered:statements"


def test_repeat_key_keeps_denial_and_skips_empty_parts():
    yes = {"labels": ["Statement", "Fact"], "subject": "The user", "predicate": "eats", "object": "meat"}
    no = {**yes, "denial": True}
    assert W.repeat_key(yes) != W.repeat_key(no)
    assert W.repeat_key({**yes, "object": "  "}) is None
    assert W.repeat_key({"labels": ["Statement", "Preference"], "kind": "preference", "text": ""}) is None
    assert W.repeat_key({"labels": ["Statement", "Fact"], "text": "A  b"}) == ("fact", "a b", False)


def test_digest_follows_content_not_counts():
    """R4: a reflection listing another observation, with the same number of sources, changes the digest."""
    config = _cfg(enabled=True, by_relevance=True, relevance_rules=("covered_observation",))
    rows = {"observation": [{"id": "o1", "endTime": days(9), "conversationId": "c"},
                            {"id": "o2", "endTime": days(9), "conversationId": "c"}]}
    one = W.build_inputs(LAST, rows, [], [], [], [{"conversationId": "c", "sourceObsIds": ["o1"]}], config, 0)
    two = W.build_inputs(LAST, rows, [], [], [], [{"conversationId": "c", "sourceObsIds": ["o2"]}], config, 0)
    assert W.inputs_digest(one, "f") != W.inputs_digest(two, "f")


@pytest.mark.parametrize("change", [
    {"retention.kinds": ["entity"]}, {"retention.kinds": []}, {"retention.reference": "now"},
    {"retention.demote_after_days": 0}, {"retention.archive_after_days": 90},
    {"retention.superseded_archive_after_days": -1}, {"retention.relevance_rules": ["superseded", "superseded"]},
    {"retention.relevance_rules": ["forgotten"]}, {"retention.salience_floor": 2}, {"retention.min_reads": 0},
    {"retention.buffer_ids": 0}, {"retention.batch_rows": 0}, {"context.retention": "hide"},
    {"context.retention_demote_factor": 0}, {"context.retention_demote_factor": 1.5}, {"context.retention_overfetch": 0},
    {"context.recency_weight": 0}, {"context.recency_half_life_days": float("inf")}, {"context.recency_reference": "x"},
    {"search.exclude_archived": 1}, {"search.archived_overfetch": 0}])
def test_values_are_checked(change):
    with pytest.raises(ConfigError, match=next(iter(change)).replace(".", r"\.")):
        CONFIG.with_values(change)


def test_defaults_are_off():
    config = CONFIG
    assert config.retention.enabled is False and config.retention.by_age is False
    assert config.retention.by_relevance is False and config.retention.record_retrievals is False
    assert config.context.retention == "ignore" and config.context.recency is False
    assert config.search.exclude_archived is False
    assert config.with_values({"retention.kinds": ["message"]}).retention.kinds == ("message",)


# --- Off, preflight ---------------------------------------------------------------------------------


async def test_off_flush_writes_nothing_and_forget_lists(store):
    recording = RecordingStore(store)
    memory = memory_of(recording)
    await memory.setup()
    await message(memory, "u1", "hello", days(400))
    recording.reset()
    assert await memory.flush() == FlushResult((), 0, 0)
    assert recording.calls == []
    assert memory._retrievals is None
    await memory.context("hello", Scope("u1"))
    assert memory._retrievals is None and not any("retention" in str(c[1]) for c in recording.calls)
    assert Q.FORGET_RETENTION_COVERS in Q.forget_statements(Scope("u1", conversation_id="c"))
    assert Q.FORGET_RETENTION_COVERS not in Q.forget_statements(Scope("u1"))


@pytest.mark.parametrize("values, message", [
    ({"retention.enabled": True}, "neither retention.by_age nor retention.by_relevance"),
    ({**REL, "retention.relevance_rules": ["low_salience"]}, "salience.enabled"),
    ({**REL, "retention.relevance_rules": ["never_retrieved"]}, "retention.record_retrievals"),
    # covered_message is the rule that needs the Statements section; it is set by name since the
    # owner's decision of 2026-11-28 (D12).
    ({**REL, "retention.relevance_rules": ["superseded", "covered_message"], "context.statements": False},
     "context.statements"),
])
async def test_preflight_errors_before_any_write(store, values, message):
    recording = RecordingStore(store)
    memory = memory_of(recording, values)
    await memory.setup()
    await message_and_reset(memory, recording)
    with pytest.raises(ConfigError, match=message):
        await memory.flush()
    assert recording.writes == []


async def message_and_reset(memory, recording):
    await message(memory, "u1", "hello", days(1))
    recording.reset()


# --- Row 22: by age ------------------------------------------------------------------------------


async def test_age_policy(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    old = await message(memory, "u1", "old turn", days(400))
    mid = await message(memory, "u1", "middle turn", days(100))
    new = await message(memory, "u1", "recent turn", days(10))
    system = await message(memory, "u1", "be brief", days(400), role="system")
    await message(memory, "u1", "latest", LAST)
    said = await message(memory, "u1", "I live in Porto", days(400))
    porto = await statement(memory, "u1", "The user lives in Porto", days(400), source=said)
    again = await message(memory, "u1", "still in Porto", days(5), conversation="c2")
    await statement(memory, "u1", "The user lives in Porto", days(5), source=again, conversation="c2")
    meat = await statement(memory, "u1", "The user eats meat", days(400), source=old, subject="the user",
                           predicate="eats", obj="meat")
    await statement(memory, "u1", "The user does not eat meat", days(5), source=again, subject="the user",
                    predicate="eats", obj="meat", denial=True, conversation="c2")
    instruction = await statement(memory, "u1", "Answer in French", days(400), source=old, label="Preference",
                                  kind="instruction")
    explicit = await statement(memory, "u1", "An explicit fact", days(400))
    learned = await statement(memory, "u1", "A learned decision", days(400), source=old, origin="learn")
    result = await memory.flush()
    found = await states(store)
    assert found[old] == ("archived", "age") and found[mid] == ("demoted", "age")
    assert new not in found and system not in found
    assert porto not in found and said not in found  # restated 5 days before: its touch moved, and its turn's
    assert found[meat] == ("archived", "age")  # a denial is not a restatement of its positive (R1)
    assert instruction not in found and explicit not in found and learned not in found
    written = report(result).written
    assert written["archived:age"] >= 2 and written["demoted:age"] == 1 and written["users_run"] == 1


async def test_superseded_first(store):
    memory = memory_of(store, {**AGE, "retention.superseded_archive_after_days": 30})
    await memory.setup()
    src = await message(memory, "u1", "budget talk", days(1))
    await message(memory, "u1", "latest", LAST)
    early = await statement(memory, "u1", "Budget is 100", days(50), source=src)
    later = await statement(memory, "u1", "Budget is 200", days(40), source=src)
    recent = await statement(memory, "u1", "Car is red", days(20), source=src)
    newer = await statement(memory, "u1", "Car is blue", days(10), source=src)
    unclosed = await statement(memory, "u1", "Bike is old", days(20), source=src)
    other = await statement(memory, "u1", "Bike is new", days(10), source=src)
    pref = await statement(memory, "u1", "Likes tea", days(400), source=src, label="Preference", kind="preference")
    pref2 = await statement(memory, "u1", "Likes coffee", days(30), source=src, label="Preference", kind="preference")
    plain = await statement(memory, "u1", "Likes jazz", days(400), source=src, label="Preference", kind="preference")
    for a, b in ((early, later), (recent, newer), (pref, pref2)):
        await supersede(memory, a, b)
    await memory.store.write("MATCH (a:Statement {id: $a}), (b:Statement {id: $b}) CREATE (a)-[:SUPERSEDED_BY "
                             "{closed: false}]->(b)", {"a": unclosed, "b": other})
    await memory.flush()
    found = await states(store)
    assert found[early] == ("archived", "age:superseded")  # replaced 40 days before the reference
    assert found[recent] == ("demoted", "age:superseded")  # replaced 10 days before: demoted at once
    assert unclosed not in found and later not in found
    assert found[pref] == ("archived", "age:superseded") and plain not in found  # a plain old preference never
    # restated after its replacement: no longer superseded
    restate = await statement(memory, "u1", "Car is red", days(2), source=src)
    await memory.flush()
    found = await states(store)
    assert recent not in found and restate not in found


async def test_reference_history_clock_and_future_bound(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    m = await message(memory, "u1", "said once", days(30))
    await message(memory, "u1", "latest", LAST)
    await memory.flush()
    assert m not in await states(store)
    clock = memory_of(store, {**AGE, "retention.reference": "clock"})  # the clock is five months after LAST
    await clock.flush()
    assert (await states(store))[m] == ("demoted", "age")
    # R5: a message dated past the clock does not move the reference beyond it
    future = memory_of(store, AGE)
    await message(future, "u1", "from the future", NOW + timedelta(days=500))
    result = await future.flush()
    assert report(result).written.get("users_future_reference") == 1
    assert (await states(store))[m] == ("demoted", "age")  # 30 + 151 days before the clock, not 680


async def test_second_flush_writes_nothing(store):
    recording = RecordingStore(store)
    memory = memory_of(recording, AGE)
    await memory.setup()
    await message(memory, "u1", "old", days(400))
    await message(memory, "u1", "latest", LAST)
    first = await memory.flush()
    assert report(first).written["users_run"] == 1
    recording.reset()
    second = await memory.flush()
    assert report(second).written == {"users_current": 1}
    assert recording.writes == []


async def test_resumable_after_a_failed_user(store):
    failing = {"on": False}
    recording = RecordingStore(store, fail=lambda kind, payload: failing["on"] and kind == "write_batch"
                               and any(params.get("userId") == "u2" for _, params in payload))
    memory = memory_of(recording, AGE)
    await memory.setup()
    for user in ("u1", "u2"):
        await message(memory, user, "old", days(400))
        await message(memory, user, "latest", LAST)
    failing["on"] = True
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    assert any("user u2" in f for f in report(raised.value.result).failed)
    assert len(await states(store, "u1")) == 1 and await states(store, "u2") == {}
    failing["on"] = False
    await memory.flush()
    assert len(await states(store, "u2")) == 1


async def test_kinds_not_subject_are_cleared_and_returned_counted(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    m = await message(memory, "u1", "old", days(400))
    await message(memory, "u1", "latest", LAST)
    await observation(memory, "u1", "o1", days(400))
    await memory.flush()
    assert set(await states(store)) == {m, "o1"}
    narrow = memory_of(store, {**AGE, "retention.kinds": ["message"]})
    result = await narrow.flush()
    assert set(await states(store)) == {m}
    assert report(result).written["returned"] == 1


# --- Row 23: by relevance ------------------------------------------------------------------------


async def test_covered_rules(store):
    memory = memory_of(store, {**REL, "retention.relevance_rules": ["superseded", "covered_message", "covered_observation"]})
    await memory.setup()
    turn = await message(memory, "u1", "my budget is 100 now", days(30))
    young = await message(memory, "u1", "and the car is red", days(3))  # under relevance_min_age_days (R3b)
    bare = await message(memory, "u1", "nothing distilled", days(30))
    await message(memory, "u1", "latest", LAST)
    b1 = await statement(memory, "u1", "Budget is 100", days(30), source=turn)
    b2 = await statement(memory, "u1", "Budget is 200", days(20), source=turn)
    await statement(memory, "u1", "Car is red", days(3), source=young)
    turn2 = await message(memory, "u1", "the car was green, now yellow", days(30))
    young_old = await statement(memory, "u1", "Car was green", days(30), source=turn2)
    await statement(memory, "u1", "Car is yellow", days(3), source=turn2)
    await supersede(memory, b1, b2)
    await supersede(memory, young_old, (await memory.store.read(
        "MATCH (s:Statement {text: 'Car is yellow'}) RETURN s.id AS id", {}))[0]["id"])
    await observation(memory, "u1", "o1", days(30))
    await observation(memory, "u1", "o2", days(30))
    await observation(memory, "u1", "o3", days(30), conversation=None)
    await reflection(memory, "u1", "r1", ["o1"])
    await memory.store.write("MATCH (c:Conversation {id: 'c-u1'}) CREATE (c)-[:HAS_REFLECTION]->(:Reflection "
                             "{id: 'r0', conversationId: 'c-u1', sourceObsIds: ['o2'], supersededById: 'r1'})", {})
    result = await memory.flush()
    found = await states(store)
    assert found[b1] == ("archived", "covered:superseded")
    assert found[turn] == ("archived", "covered:statements")  # both statements shown elsewhere
    assert young not in found, found.get(young)
    assert young_old not in found, found.get(young_old)  # replaced 3 days before: under the minimum age
    assert bare not in found and found[turn2] == ("archived", "covered:statements")
    assert found["o1"] == ("archived", "covered:reflection") and "o2" not in found  # only a live reflection covers
    assert report(result).written["archived:covered:reflection"] == 1
    # the way back: the closing link goes, and the next flush brings b1 back
    await memory.store.write("MATCH (:Statement {id: $a})-[r:SUPERSEDED_BY]->() DELETE r", {"a": b1})
    result = await memory.flush()
    assert b1 not in await states(store) and report(result).written["returned"] >= 1


async def test_low_salience_demotes(store):
    values = {**REL, "salience.enabled": True, "retention.relevance_rules": ["low_salience"],
              "retention.kinds": ["message"]}
    memory = memory_of(store, values)
    await memory.setup()
    lone = await message(memory, "u1", "nothing links here", days(30))
    linked = await message(memory, "u1", "this one has a statement", days(30))
    fresh = await message(memory, "u1", "too young", days(1))
    await message(memory, "u1", "latest", LAST)
    await statement(memory, "u1", "A fact", days(30), source=linked)
    await memory.flush()
    found = await states(store)
    assert found[lone] == ("demoted", "low_salience") and linked not in found and fresh not in found


async def test_retention_preserves_retrievals_and_the_original_error_during_an_outage(store, monkeypatch):
    import asyncio

    from neo4j_agent_memory._forget import ErasureVersion
    from neo4j_agent_memory.write.stage_run import StageRun

    memory = memory_of(store, {**AGE, "retention.record_retrievals": True})
    await memory.setup()
    mid = await message(memory, "u", "Read before outage", LAST)
    buffered = {"ids": {mid: (1, LAST)}, "reads": 1, "version": ErasureVersion()}
    memory._retrievals = {"u": buffered}
    step = W.RetentionStep(memory)
    run = StageRun(memory, step, asyncio.Semaphore(1))

    async def write_failure(*args, **kwargs):
        raise RuntimeError("original retention write failure")

    async def admission_failure(user):
        raise ConnectionError("store unavailable")

    monkeypatch.setattr(step, "_one", write_failure)
    monkeypatch.setattr(run, "admits", admission_failure)
    await step.run(run, None)
    assert run.failed == ["user u: RuntimeError: original retention write failure"]
    assert memory._retrievals == {"u": buffered}


async def test_standalone_retention_cannot_commit_after_a_peer_erasure_without_a_buffer(store, monkeypatch):
    from neo4j_agent_memory import engine

    memory = memory_of(store, AGE)
    peer = memory_of(store, AGE)
    await memory.setup()
    await message(memory, "u", "before erasure", LAST)
    read = store.read
    erased = False

    async def erase_after_read(query, params):
        nonlocal erased
        rows = await read(query, params)
        if query == Q.RETENTION_MESSAGES and not erased:
            erased = True
            await peer.forget(Scope("u"))
        return rows

    monkeypatch.setattr(store, "read", erase_after_read)
    await engine.run_analysis(memory, "retention", Scope("u"))
    assert erased
    assert not await read("MATCH (p:PipelineMeta {id:'analysis:retention:u'}) RETURN p.id AS id", {})


async def test_cancelled_retention_leaves_retrievals_with_the_in_flight_commit(store, monkeypatch):
    import asyncio

    from neo4j_agent_memory._forget import ErasureVersion
    from neo4j_agent_memory.write.stage_run import StageRun

    memory = memory_of(store, {**AGE, "retention.record_retrievals": True})
    await memory.setup()
    mid = await message(memory, "u", "read once", LAST)
    memory._retrievals = {"u": {"ids": {mid: (1, LAST)}, "reads": 1, "version": ErasureVersion()}}
    step = W.RetentionStep(memory)
    run = StageRun(memory, step, asyncio.Semaphore(1))
    original = run.write_for_user
    entered, release, committed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        entered.set()
        await release.wait()
        try:
            return await original(*args, **kwargs)
        finally:
            committed.set()

    monkeypatch.setattr(run, "write_for_user", delayed)
    flushing = asyncio.create_task(step.run(run, None))
    await asyncio.wait_for(entered.wait(), timeout=5)
    flushing.cancel()
    await asyncio.sleep(0)
    flushing.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await flushing
        assert memory._retrievals == {}
    finally:
        release.set()
        await asyncio.wait_for(committed.wait(), timeout=5)
    await step.run(StageRun(memory, step, asyncio.Semaphore(1)), None)
    assert await store.read("MATCH (m:Message {id:$id}) RETURN m.retentionRetrievals AS n", {"id": mid}) == [{"n": 1}]


async def test_retrievals_buffered_never_retrieved_and_refresh(store):
    values = {**REL, "retention.relevance_rules": ["never_retrieved"], "retention.record_retrievals": True,
              "retention.min_reads": 2, "retention.kinds": ["message"], "context.assemble": True}
    recording = RecordingStore(store)
    memory = memory_of(recording, values)
    await memory.setup()
    shown = await message(memory, "u1", "the zebra story", days(30))
    unseen = await message(memory, "u1", "a quiet remark", days(30))
    await message(memory, "u1", "latest", LAST)
    recording.reset()
    for _ in range(2):
        await memory.context("zebra", Scope("u1"))
    assert recording.writes == []  # a read never writes (A5)
    assert memory._retrievals["u1"]["reads"] == 2 and shown in memory._retrievals["u1"]["ids"]
    result = await memory.flush()
    assert report(result).written["retrievals"] >= 1 and memory._retrievals == {}
    found = await states(store)
    rows = await store.read("MATCH (m:Message {id: $id}) RETURN m.retentionRetrievals AS n", {"id": shown})
    assert rows[0]["n"] == 2
    record = await store.read("MATCH (p:PipelineMeta {id: 'analysis:retention:u1'}) RETURN p.retentionReads AS r", {})
    assert record[0]["r"] == 2
    assert shown not in found and found.get(unseen) is None or found[unseen] == ("demoted", "never_retrieved")
    assert found[unseen] == ("demoted", "never_retrieved")
    # a read-only Memory records nothing
    reader = memory_of(store, values, read_only=True)
    await reader.context("zebra", Scope("u1"))
    assert reader._retrievals is None
    # the cap is counted, and forget clears the user's entries
    capped = memory_of(store, {**values, "retention.buffer_ids": 1})
    await capped.context("zebra quiet remark latest", Scope("u1"))
    assert len(capped._retrievals["u1"]["ids"]) == 1 and capped._retrievals_dropped >= 1
    await capped.forget(Scope("u1", conversation_id="c-none"))
    assert "u1" not in capped._retrievals


async def test_retrieval_refreshes_age(store):
    values = {**AGE, "retention.record_retrievals": True, "context.assemble": True, "context.retention": "include"}
    memory = memory_of(store, values)
    await memory.setup()
    old = await message(memory, "u1", "the walrus tale", days(100))
    await message(memory, "u1", "latest", LAST)
    await memory.flush()
    assert (await states(store))[old] == ("demoted", "age")
    await memory.context("walrus", Scope("u1"))
    await memory.flush()
    assert old not in await states(store)  # retrieved: touched at the reference of that flush


@pytest.mark.parametrize("interruption", ["takeover", "erasure"])
async def test_retrievals_survive_a_lost_commit_only_when_the_user_remains(store, monkeypatch, interruption):
    from neo4j_agent_memory.write.leases import FlushLeases

    now = NOW
    config = CONFIG.with_values({**AGE, "retention.record_retrievals": True, "context.assemble": True,
                                 "context.retention": "include", "flush.lease_seconds": 1})
    memory = Memory(store, config=config, clock=lambda: now)
    peer = Memory(store, config=config, clock=lambda: now)
    await memory.setup()
    old = await message(memory, "u1", "the walrus tale", days(100))
    await message(memory, "u1", "latest", LAST)
    await memory.flush()
    await memory.context("walrus", Scope("u1"))
    successor = FlushLeases(peer)
    write = memory._write_for_user

    async def interrupt(user, ops, **kwargs):
        nonlocal now
        # The pending reads are already in this transaction's proposed counts.
        assert user == "u1" and not memory._retrievals
        now += timedelta(seconds=2)
        if interruption == "takeover":
            assert await successor.analysis("retention", user)
            # A read arriving while the batch is in flight must also survive.
            await memory.context("walrus", Scope(user))
        else:
            await peer.forget(Scope(user))
        return await write(user, ops, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(memory, "_write_for_user", interrupt)
            result = await memory.flush()
    finally:
        await successor.release()
    assert not report(result).written
    if interruption == "erasure":
        assert report(result).dropped == {"the user is being forgotten": 1}
        assert not memory._retrievals and not await states(store)
        return
    assert result.deferred and result.held == (("retention", "u1"),)
    assert report(result).dropped == {"the flush claim was lost": 1}
    assert memory._retrievals["u1"]["reads"] == 2
    assert (await states(store))[old] == ("demoted", "age")
    await memory.flush()
    assert not memory._retrievals and old not in await states(store)
    assert await store.read("MATCH (m:Message {id:$id}) RETURN m.retentionRetrievals AS n", {"id": old}) == [{"n": 2}]


# --- Audit, undo, forget, isolation -----------------------------------------------------------


async def test_reinstate_release_clear_list(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    old = await message(memory, "u1", "old", days(400))
    other = await message(memory, "u2", "old too", days(400))
    await message(memory, "u1", "latest", LAST)
    await message(memory, "u2", "latest", LAST)
    await memory.flush()
    listed = await memory.retention.archived(Scope("u1"))  # ADR 0114, public since 2026-11-28
    assert [(r.id, r.state, r.reason, r.policy) for r in listed] == [(old, "archived", "age", "age")]
    assert listed[0].since == LAST and listed[0].touched_at == days(400)
    assert await memory.retention.reinstate(Scope("u1"), [old, other]) == 1  # another user's id is ignored
    await memory.flush()
    assert (await states(store))[old] == ("kept", "kept:caller")
    assert (await states(store, "u2"))[other] == ("archived", "age")
    assert await memory.retention.release(Scope("u1"), [old]) == 1
    await memory.flush()
    assert (await states(store))[old] == ("archived", "age")
    assert await memory.retention.clear(Scope("u1")) == 1
    assert await states(store) == {} and (await states(store, "u2"))[other] == ("archived", "age")
    reader = memory_of(store, AGE, read_only=True)
    with pytest.raises(ReadOnlyError):
        await reader.retention.reinstate(Scope("u1"), [old])


async def test_forget_removes_states_and_repairs_covers(store):
    memory = memory_of(store, {**REL, "retention.relevance_rules": ["superseded"], "retention.relevance_min_age_days": 0})
    await memory.setup()
    src = await message(memory, "u1", "a turn", days(10), conversation="A")
    b_src = await message(memory, "u1", "b turn", days(5), conversation="B")
    await message(memory, "u1", "latest", LAST, conversation="A")
    early = await statement(memory, "u1", "Value is 1", days(10), source=src, conversation="A")
    later = await statement(memory, "u1", "Value is 2", days(5), source=b_src, conversation="B")
    await supersede(memory, early, later)
    other = await message(memory, "u2", "old", days(400))
    await statement(memory, "u2", "Other is 1", days(10), source=other)
    await memory.flush()
    assert (await states(store))[early] == ("archived", "covered:superseded")
    # One more than before rows 22 and 23 (FORGET_RETENTION_COVERS), and one for schema version 2's
    # DELETE_USER_ALIASES (a no-op with a conversation); the analysis deletes grew at the merge.
    assert len(Q.forget_statements(Scope("u1", conversation_id="B"))) == 21 + len(Q.ANALYSIS_FORGET)
    await memory.forget(Scope("u1", conversation_id="B"))
    assert early not in await states(store)  # its replacement went: current again at once
    record = await store.read("MATCH (p:PipelineMeta {id: 'analysis:retention:u1'}) RETURN p.id AS id", {})
    assert record == []
    await memory.flush()
    await memory.forget(Scope("u1"))
    left = await store.read("MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n", {})
    assert left[0]["n"] == 0
    assert await store.read("MATCH (m:Message {id: $id}) RETURN m.id AS id", {"id": other})  # u2 untouched


async def test_scope_isolation(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    mine = await message(memory, "u1", "old", days(400))
    theirs = await message(memory, "u2", "recent", days(1))
    await message(memory, "u1", "latest", LAST)
    shared = await message(memory, "", "shared old", days(400), conversation="shared-c")
    await memory.flush()
    assert set(await states(store)) == {mine}
    assert await states(store, "u2") == {}
    rows = await store.read("MATCH (m:Message {id: $id}) RETURN m.retention AS r", {"id": shared})
    assert rows[0]["r"] is None  # the shared scope is never subject (A1)
    assert theirs


async def test_the_default_rules_leave_out_covered_message(store):
    """The owner's decision of 2026-11-28 (D12, ADR 0112's dated note): covered_message is set by
    name. With the default rules, relevance-based retention needs no Statements section."""
    from neo4j_agent_memory import MemoryConfig

    assert MemoryConfig().retention.relevance_rules == ("superseded", "covered_observation")
    memory = memory_of(store, {**REL, "context.statements": False})
    await memory.setup()
    await message(memory, "u1", "hello", days(1))
    result = await memory.flush()
    assert [r.stage for r in result.stages] == ["retention"]
