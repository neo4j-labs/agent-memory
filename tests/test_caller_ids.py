"""Caller ids and times on the writes that mint them (ADR 0239): `start_trace`, `add_step`,
`record_tool_call`, `complete_trace`, `add_fact` and `add_preference`. A replay with the same id
and values returns the stored record and leaves the store as it was; other values raise
IdConflictError, an id another scope holds raises ScopeError, and neither writes anything. Times
are stored as given; an id is used exactly as given, and one the stores cannot keep as given is
refused. A writer that did not see the id (another process) writes nothing over it and is told,
on both engines; two writers at once store one."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI, axis
from neo4j_agent_memory import EmbeddingConfig, IdConflictError, Memory, MemoryConfig, Scope, ScopeError
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.namespaces._ids import MAX_ID_CHARS
from neo4j_agent_memory.stores import Neo4jStore
from support.recording import dump, recording_memory, writes

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
LISBON = timezone(timedelta(hours=1))
ALICE = Scope("alice", conversation_id="c1")
BOB = Scope("bob", conversation_id="bob-c")
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


class CountingEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return axis(len(text) % DIM)


async def make(store: Any) -> Memory:
    return await recording_memory(store, CountingEmbedder(), CONFIG, T0 + timedelta(hours=1))


async def write_all(memory: Memory) -> dict[str, Any]:
    """One record of each of the six calls, every one with the caller's id and time."""
    r, lt = memory.reasoning, memory.long_term
    out = {
        "start_trace": await r.start_trace(ALICE, "plan the trip", trace_id="t-1", started_at=T0),
        "add_step": await r.add_step(ALICE, "t-1", thought="look", action="search", observation="three hotels",
                                     step_id="s-1", created_at=T0 + timedelta(minutes=1)),
        "record_tool_call": await r.record_tool_call(ALICE, "s-1", "search", {"q": "lisbon"}, result={"hits": 3},
                                                     duration_ms=12, tool_call_id="tc-1",
                                                     created_at=T0 + timedelta(minutes=2)),
        "complete_trace": await r.complete_trace(ALICE, "t-1", outcome="booked", success=True,
                                                 completed_at=T0 + timedelta(minutes=3)),
        "add_fact": await lt.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros", statement_id="f-1"),
        "add_preference": await lt.add_preference(ALICE, "travel", "Prefers trains", context="in Europe",
                                                  statement_id="p-1"),
    }
    out["start_trace"] = out["complete_trace"]  # replayed after completion, the trace is returned as it is now
    return out


@dataclass(frozen=True)
class Call:
    name: str
    same: Callable[[Memory], Awaitable[Any]]  # the call of `write_all`, again; the times in another zone
    other: Callable[[Memory], Awaitable[Any]]  # the same id with one value changed

    def __str__(self) -> str:
        return self.name


CALLS = [
    Call("start_trace",
         lambda m: m.reasoning.start_trace(ALICE, "plan the trip", trace_id="t-1", started_at=T0.astimezone(LISBON)),
         lambda m: m.reasoning.start_trace(ALICE, "plan another trip", trace_id="t-1", started_at=T0)),
    Call("add_step",
         lambda m: m.reasoning.add_step(ALICE, "t-1", thought="look", action="search", observation="three hotels",
                                        step_id="s-1", created_at=(T0 + timedelta(minutes=1)).astimezone(LISBON)),
         lambda m: m.reasoning.add_step(ALICE, "t-1", thought="look", action="search", observation="no hotel",
                                        step_id="s-1", created_at=T0 + timedelta(minutes=1))),
    Call("record_tool_call",
         lambda m: m.reasoning.record_tool_call(ALICE, "s-1", "search", {"q": "lisbon"}, result={"hits": 3},
                                                status="success", duration_ms=12, tool_call_id="tc-1",
                                                created_at=T0 + timedelta(minutes=2)),
         lambda m: m.reasoning.record_tool_call(ALICE, "s-1", "search", {"q": "lisbon"}, result={"hits": 3},
                                                status="error", duration_ms=12, tool_call_id="tc-1",
                                                created_at=T0 + timedelta(minutes=2))),
    Call("complete_trace",
         lambda m: m.reasoning.complete_trace(ALICE, "t-1", outcome="booked", success=True,
                                              completed_at=(T0 + timedelta(minutes=3)).astimezone(LISBON)),
         lambda m: m.reasoning.complete_trace(ALICE, "t-1", outcome="cancelled", success=False,
                                              completed_at=T0 + timedelta(minutes=3))),
    Call("add_fact",
         lambda m: m.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros", statement_id="f-1"),
         lambda m: m.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "7000 euros", statement_id="f-1")),
    Call("add_preference",
         lambda m: m.long_term.add_preference(ALICE, "travel", "Prefers trains", context="in Europe", statement_id="p-1"),
         lambda m: m.long_term.add_preference(ALICE, "travel", "Prefers trains", statement_id="p-1")),
]


@pytest.mark.w0_exit
@pytest.mark.parametrize("call", CALLS, ids=str)
async def test_a_replay_returns_the_stored_record_and_changes_nothing(store, call):
    memory = await make(store)
    first = await write_all(memory)
    before, embedded = await dump(store), list(memory.embedder.texts)
    memory.store.calls.clear()
    assert await call.same(memory) == first[call.name]
    assert writes(memory) == []
    # Replaying a caller-supplied timestamp also checks the erasure cutoff.
    reads = [row[1] for row in memory.store.calls if row[1] != Q.FORGET_JOB]
    if call.name not in ("add_fact", "add_preference"):
        assert reads.pop(0) == Q.FORGET_ADMISSION
    assert len(reads) == 1
    assert memory.embedder.texts == embedded  # nothing embedded again
    assert await dump(store) == before


@pytest.mark.w0_exit
@pytest.mark.parametrize("call", CALLS, ids=str)
async def test_the_same_id_with_other_values_is_refused_and_writes_nothing(store, call):
    memory = await make(store)
    await write_all(memory)
    before = await dump(store)
    memory.store.calls.clear()
    with pytest.raises(IdConflictError, match="exists with other values; ids are not reused"):
        await call.other(memory)
    assert writes(memory) == []
    assert await dump(store) == before


async def test_caller_times_are_stored_as_given(store):
    memory = await make(store)
    await write_all(memory)
    trace = await memory.reasoning.get_trace_with_steps(ALICE, "t-1")
    (step,) = trace.steps
    (call,) = step.tool_calls
    assert (trace.started_at, step.created_at, call.created_at, trace.completed_at) == (
        T0, T0 + timedelta(minutes=1), T0 + timedelta(minutes=2), T0 + timedelta(minutes=3))
    assert (trace.id, step.id, call.id) == ("t-1", "s-1", "tc-1")


async def test_a_time_must_be_timezone_aware(store):
    memory = await make(store)
    naive = datetime(2026, 12, 1, 9, 0)
    with pytest.raises(ValueError, match="started_at must be a timezone-aware datetime"):
        await memory.reasoning.start_trace(ALICE, "task", started_at=naive)
    trace = await memory.reasoning.start_trace(ALICE, "task")
    with pytest.raises(ValueError, match="created_at must be a timezone-aware datetime"):
        await memory.reasoning.add_step(ALICE, trace.id, created_at=naive)
    with pytest.raises(ValueError, match="completed_at must be a timezone-aware datetime"):
        await memory.reasoning.complete_trace(ALICE, trace.id, completed_at=naive)


async def test_without_ids_every_call_still_writes_a_new_record(store):
    memory = await make(store)
    first = await memory.reasoning.start_trace(ALICE, "plan the trip")
    second = await memory.reasoning.start_trace(ALICE, "plan the trip")
    assert first.id != second.id
    facts = [await memory.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros") for _ in range(2)]
    assert facts[0].id != facts[1].id
    done = await memory.reasoning.complete_trace(ALICE, first.id, outcome="booked")
    again = await memory.reasoning.complete_trace(ALICE, first.id, outcome="cancelled")  # completed again, as before
    assert (done.outcome, again.outcome) == ("booked", "cancelled")


async def test_a_trace_replayed_with_another_session_id_is_a_conflict(store):
    """`session_id` belongs to the conversation; on a replay it is compared too, when one is
    given (`None` is compared with nothing). Refused before the task is embedded."""
    memory = await make(store)
    await memory.reasoning.start_trace(ALICE, "task", trace_id="t-1", session_id="s-1")
    before, embedded = await dump(store), list(memory.embedder.texts)
    memory.store.calls.clear()
    with pytest.raises(IdConflictError, match="exists with other values; ids are not reused"):
        await memory.reasoning.start_trace(ALICE, "task", trace_id="t-1", session_id="s-2")
    assert writes(memory) == [] and memory.embedder.texts == embedded
    assert await dump(store) == before
    assert (await memory.reasoning.start_trace(ALICE, "task", trace_id="t-1", session_id="s-1")).id == "t-1"
    assert (await memory.reasoning.start_trace(ALICE, "task", trace_id="t-1")).id == "t-1"


async def test_the_same_users_id_in_another_conversation_or_of_another_kind_is_a_conflict(store):
    memory = await make(store)
    await write_all(memory)
    elsewhere = Scope("alice", conversation_id="c2")
    before = await dump(store)
    with pytest.raises(IdConflictError):
        await memory.reasoning.start_trace(elsewhere, "plan the trip", trace_id="t-1", started_at=T0)
    with pytest.raises(IdConflictError):
        await memory.long_term.add_fact(elsewhere, "user", "HAS_BUDGET", "6200 euros", statement_id="f-1")
    with pytest.raises(IdConflictError, match="preference f-1"):  # a fact's id given to a preference
        await memory.long_term.add_preference(ALICE, "travel", "Prefers trains", statement_id="f-1")
    other = await memory.reasoning.start_trace(ALICE, "another task", trace_id="t-2")
    before = await dump(store)
    with pytest.raises(IdConflictError):  # the step's id, on another trace
        await memory.reasoning.add_step(ALICE, other.id, thought="look", action="search", observation="three hotels",
                                        step_id="s-1")
    assert await dump(store) == before


async def test_an_id_of_another_kind_of_record_is_free(store):
    """Each label has its own ids: a fact may take a message's or a trace's id."""
    memory = await make(store)
    await memory.remember(ALICE, [{"id": "shared-id", "role": "user", "content": "hello"}])
    await memory.reasoning.start_trace(ALICE, "task", trace_id="shared-id")
    fact = await memory.long_term.add_fact(ALICE, "user", "SAID", "hello", statement_id="shared-id")
    assert fact.id == "shared-id"


async def test_an_id_another_user_holds_is_refused_before_anything_is_written(store):
    """Not an IdConflictError: the message is the one other scopes' ids get, and bob's new
    conversation is not created on the way."""
    memory = await make(store)
    await write_all(memory)
    bob_trace = await memory.reasoning.start_trace(BOB, "bob's task")
    bob_step = await memory.reasoning.add_step(BOB, bob_trace.id)
    new = Scope("bob", conversation_id="bob-new")
    before = await dump(store)
    refused = [
        ("trace t-1", memory.reasoning.start_trace(new, "plan the trip", trace_id="t-1", started_at=T0)),
        ("step s-1", memory.reasoning.add_step(BOB, bob_trace.id, step_id="s-1")),
        ("tool call tc-1", memory.reasoning.record_tool_call(BOB, bob_step.id, "search", {}, tool_call_id="tc-1")),
        ("fact f-1", memory.long_term.add_fact(new, "user", "HAS_BUDGET", "6200 euros", statement_id="f-1")),
        ("preference p-1", memory.long_term.add_preference(new, "travel", "Prefers trains", statement_id="p-1")),
    ]
    for named, call in refused:
        with pytest.raises(ScopeError) as raised:
            await call
        assert type(raised.value) is ScopeError and str(raised.value) == f"{named} belongs to another scope"
    assert await dump(store) == before
    assert await memory.short_term.get_conversation(new) is None


async def test_one_memory_writing_one_id_at_once_writes_it_once(store):
    """Within one Memory the read and the write of an id are serialised: the same values give the
    record to both callers; other values give it to one and IdConflictError to the other."""
    memory = await make(store)
    same = await asyncio.gather(*(memory.reasoning.start_trace(ALICE, "task", trace_id="t-same", started_at=T0)
                                  for _ in range(4)))
    assert {trace.id for trace in same} == {"t-same"} and len(set(same)) == 1
    results = await asyncio.gather(*(memory.long_term.add_fact(ALICE, "user", "HAS", str(i), statement_id="f-race")
                                     for i in range(4)), return_exceptions=True)
    assert sum(not isinstance(r, BaseException) for r in results) == 1
    assert all(isinstance(r, IdConflictError) for r in results if isinstance(r, BaseException))
    rows = await store.read("MATCH (s:Statement {id: 'f-race'}) RETURN s.object AS object", {})
    assert len(rows) == 1


# --- Ids a caller may give -------------------------------------------------------------------


def id_calls(memory: Memory, value: Any) -> list[tuple[str, Any]]:
    """Every call that takes a caller's id, given `value` as that id, with its argument's name."""
    r, lt = memory.reasoning, memory.long_term
    return [
        ("trace_id", lambda: r.start_trace(ALICE, "task", trace_id=value)),
        ("step_id", lambda: r.add_step(ALICE, "t-1", step_id=value)),
        ("tool_call_id", lambda: r.record_tool_call(ALICE, "s-1", "search", {}, tool_call_id=value)),
        ("statement_id", lambda: lt.add_fact(ALICE, "user", "HAS", "x", statement_id=value)),
        ("statement_id", lambda: lt.add_preference(ALICE, "travel", "trains", statement_id=value)),
        ("decision_id", lambda: r.record_decision(ALICE, chosen="x", decision_id=value)),
        ("decision_id", lambda: r.set_decision_outcome(ALICE, value, "done")),
    ]


@pytest.mark.parametrize("value, refusal", [
    ("", "must not be empty or blank"),
    ("   ", "must not be empty or blank"),
    ("y" * (MAX_ID_CHARS + 1), f"is longer than {MAX_ID_CHARS} characters"),
    ("a\ud800b", "is not valid text: it holds a lone surrogate"),
])
async def test_an_id_the_stores_cannot_keep_as_given_is_refused_before_anything_is_sent(store, value, refusal):
    """The same on both engines, with the library's own error: an empty or blank id is not "no id"
    (which would make a new one at every retry), a longer id than Neo4j can index raises no driver
    error, and a lone surrogate is not stored altered."""
    memory = await make(store)
    await memory.reasoning.start_trace(ALICE, "task", trace_id="t-1")
    await memory.reasoning.add_step(ALICE, "t-1", step_id="s-1")
    before = await dump(store)
    memory.store.calls.clear()
    for name, call in id_calls(memory, value):
        with pytest.raises(ValueError, match=f"^{name} {refusal}"):
            await call()
    assert memory.store.calls == [] and await dump(store) == before


async def test_an_id_is_used_exactly_as_given(store):
    """The longest id of the widest characters is kept and found again; spaces around an id are
    part of it, not stripped — `decision_id` included."""
    memory = await make(store)
    longest = "😀" * MAX_ID_CHARS
    first = await memory.reasoning.start_trace(ALICE, "task", trace_id=longest)
    assert first.id == longest and await memory.reasoning.start_trace(ALICE, "task", trace_id=longest) == first
    padded = await memory.long_term.add_fact(ALICE, "user", "HAS", "x", statement_id=" f-1 ")
    assert padded.id == " f-1 "
    assert (await memory.long_term.add_fact(ALICE, "user", "HAS", "x", statement_id="f-1")).id == "f-1"
    decision = await memory.reasoning.record_decision(ALICE, chosen="x", decision_id=" d-1 ")
    assert decision.id == " d-1 "
    assert (await memory.reasoning.record_decision(ALICE, chosen="y", decision_id="d-1")).id == "d-1"


async def test_an_id_that_is_not_a_string_is_a_type_error(store):
    memory = await make(store)
    with pytest.raises(TypeError, match="trace_id must be a string, got int"):
        await memory.reasoning.start_trace(ALICE, "task", trace_id=7)


# --- A writer that did not see the id: the write is create-only ---------------------------------


class Blind:
    """A store through which the read by id before a write finds nothing: the view of a writer that
    read before another, outside its Memory, wrote the same id."""

    HELD = frozenset({Q.TRACE_HELD, Q.STEP_HELD, Q.TOOL_CALL_HELD, Q.STATEMENT_HELD})

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    async def read(self, cypher, params):
        return [] if cypher in self.HELD else await self.inner.read(cypher, params)

    async def write(self, cypher, params):
        await self.inner.write(cypher, params)

    async def write_batch(self, ops):
        await self.inner.write_batch(ops)

    async def close(self) -> None:
        await self.inner.close()


@dataclass(frozen=True)
class Kind:
    """A record that takes a caller's id: its call with one value, and that value read back."""

    name: str
    write: Callable[[Memory, str, str], Awaitable[Any]]  # (memory, id, value)
    value: Callable[[Any], str]

    def __str__(self) -> str:
        return self.name


KINDS = [
    Kind("trace", lambda m, i, v: m.reasoning.start_trace(ALICE, v, trace_id=i), lambda r: r.task),
    Kind("step", lambda m, i, v: m.reasoning.add_step(ALICE, "parent-trace", thought=v, step_id=i), lambda r: r.thought),
    Kind("tool call", lambda m, i, v: m.reasoning.record_tool_call(ALICE, "parent-step", "search", {"v": v},
                                                                     tool_call_id=i), lambda r: r.arguments["v"]),
    Kind("fact", lambda m, i, v: m.long_term.add_fact(ALICE, "user", "HAS", v, statement_id=i), lambda r: r.object),
    Kind("preference", lambda m, i, v: m.long_term.add_preference(ALICE, "travel", v, statement_id=i),
         lambda r: r.preference),
]


async def parents(memory: Memory) -> None:
    await memory.reasoning.start_trace(ALICE, "parent", trace_id="parent-trace")
    await memory.reasoning.add_step(ALICE, "parent-trace", step_id="parent-step")


@pytest.mark.parametrize("kind", KINDS, ids=str)
async def test_a_writer_that_did_not_see_the_id_changes_nothing_and_is_told(store, kind):
    first = await make(store)
    await parents(first)
    stored = await kind.write(first, "x-1", "first")
    before = await dump(store)  # the Tool node's lastUsedAt included: only a creating writer sets it
    blind = Memory(Blind(store), CountingEmbedder(), CONFIG, clock=lambda: T0 + timedelta(days=1))
    with pytest.raises(IdConflictError, match="exists with other values"):
        await kind.write(blind, "x-1", "second")
    assert await dump(store) == before
    assert kind.value(await kind.write(blind, "x-1", "first")) == kind.value(stored)  # the same values: the record
    assert await dump(store) == before


# --- Two writers of one id at once: two Memory objects, on two connections on Neo4j ------------------


@pytest.fixture
async def two_writers(store):
    """Two Memory objects over the store: on Neo4j each over its own connection, as two processes
    would be; on Relate, which has one writer per file, over the one store."""
    other = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE) if isinstance(store, Neo4jStore) else store
    first = await make(store)
    second = Memory(other, CountingEmbedder(), CONFIG, clock=lambda: T0 + timedelta(days=1))
    try:
        yield first, second
    finally:
        if other is not store:
            await other.close()


@pytest.mark.parametrize("kind", KINDS, ids=str)
async def test_two_writers_of_one_id_with_other_values_store_one_and_tell_the_other(two_writers, kind):
    first, second = two_writers
    await parents(first)
    for i in range(10):
        results = await asyncio.gather(kind.write(first, f"x-{i}", "first"), kind.write(second, f"x-{i}", "second"),
                                       return_exceptions=True)
        stored = [r for r in results if not isinstance(r, BaseException)]
        refused = [r for r in results if isinstance(r, BaseException)]
        assert len(stored) == 1 and len(refused) == 1 and isinstance(refused[0], IdConflictError), results
        assert kind.value(await kind.write(first, f"x-{i}", kind.value(stored[0]))) == kind.value(stored[0])


@pytest.mark.parametrize("kind", KINDS, ids=str)
async def test_two_writers_of_one_id_with_the_same_values_both_get_the_record(two_writers, kind):
    first, second = two_writers
    await parents(first)
    for i in range(10):
        results = await asyncio.gather(kind.write(first, f"x-{i}", "same"), kind.write(second, f"x-{i}", "same"))
        assert [kind.value(r) for r in results] == ["same", "same"] and results[0].id == results[1].id


async def test_two_writers_of_one_message_id_in_two_conversations_store_one(two_writers):
    """Messages keep their replace rule within a conversation; across conversations one id is one
    message, and the second writer is refused."""
    first, second = two_writers
    for i in range(10):
        results = await asyncio.gather(
            first.short_term.add_message(Scope("alice", conversation_id="c1"), "user", "one", message_id=f"m-{i}"),
            second.short_term.add_message(Scope("alice", conversation_id="c2"), "user", "two", message_id=f"m-{i}"),
            return_exceptions=True)
        assert sum(isinstance(r, ScopeError) for r in results) == 1, results
        assert sum(not isinstance(r, BaseException) for r in results) == 1, results


async def test_two_writers_completing_one_trace_store_one_completion(two_writers):
    """`complete_trace` with `completed_at` writes only when the trace is not completed, or
    completed with these values: one write is stored, and the other is told on its read back."""
    first, second = two_writers
    await first.reasoning.start_trace(ALICE, "task", trace_id="t-1", started_at=T0)
    done = T0 + timedelta(minutes=1)
    results = await asyncio.gather(
        first.reasoning.complete_trace(ALICE, "t-1", outcome="booked", success=True, completed_at=done),
        second.reasoning.complete_trace(ALICE, "t-1", outcome="cancelled", success=False,
                                        completed_at=done + timedelta(days=1)),
        return_exceptions=True)
    stored = [r for r in results if not isinstance(r, BaseException)]
    refused = [r for r in results if isinstance(r, BaseException)]
    assert len(stored) == 1 and len(refused) == 1 and isinstance(refused[0], IdConflictError), results
    trace = await first.reasoning.get_trace_with_steps(ALICE, "t-1")
    assert (trace.outcome, trace.completed_at) == (stored[0].outcome, stored[0].completed_at)
    same = await asyncio.gather(first.reasoning.complete_trace(ALICE, "t-1", outcome="booked", success=True,
                                                              completed_at=done),
                                second.reasoning.complete_trace(ALICE, "t-1", outcome="booked", success=True,
                                                                completed_at=done))
    assert [t.completed_at for t in same] == [done, done]


async def test_only_the_writer_that_creates_a_tool_call_updates_lastUsedAt(two_writers, store):
    """The shared Tool node's `lastUsedAt` is the creating writer's time: the writer that lost
    the race for the tool-call id leaves it as it is."""
    first, second = two_writers
    await parents(first)
    for i in range(10):
        results = await asyncio.gather(
            first.reasoning.record_tool_call(ALICE, "parent-step", "search", {"n": i}, tool_call_id=f"tc-race-{i}"),
            second.reasoning.record_tool_call(ALICE, "parent-step", "search", {"n": i + 100},
                                              tool_call_id=f"tc-race-{i}"),
            return_exceptions=True)
        stored = [r for r in results if not isinstance(r, BaseException)]
        assert len(stored) == 1 and all(isinstance(r, IdConflictError) for r in results
                                        if isinstance(r, BaseException)), results
        used = (await store.read("MATCH (t:Tool {toolName: 'search'}) RETURN t.lastUsedAt AS used", {}))[0]["used"]
        assert used == stored[0].created_at


async def test_one_memory_writing_one_id_at_once_writes_it_once_and_tells_the_rest(store):
    memory = await make(store)
    same = await asyncio.gather(*(memory.reasoning.start_trace(ALICE, "task", trace_id="t-same", started_at=T0)
                                  for _ in range(4)))
    assert {trace.id for trace in same} == {"t-same"} and len(set(same)) == 1
    results = await asyncio.gather(*(memory.long_term.add_fact(ALICE, "user", "HAS", str(i), statement_id="f-race")
                                     for i in range(4)), return_exceptions=True)
    assert sum(not isinstance(r, BaseException) for r in results) == 1
    assert all(isinstance(r, IdConflictError) for r in results if isinstance(r, BaseException))


# --- What callers of the protocol pass arrives -----------------------------------------------------


def test_the_sync_facade_passes_every_keyword_of_the_trace_calls_on():
    """A memory that implements the protocol gets the ids and times the caller gave, through
    `SyncMemory` (the tools layer and the adapters give none: the memory tools do not take them)."""
    from neo4j_agent_memory.sync import SyncMemory
    from protocol_doubles import AsyncStandIn

    standin = AsyncStandIn()
    with SyncMemory(standin, owns_memory=False) as sync:
        r = sync.reasoning
        r.start_trace(ALICE, "task", session_id="s", trace_id="t-9", started_at=T0)
        r.add_step(ALICE, "t-9", thought="look", step_id="s-9", created_at=T0)
        r.record_tool_call(ALICE, "s-9", "search", {}, status="error", error="down", duration_ms=3, tool_call_id="c-9",
                           created_at=T0)
        r.complete_trace(ALICE, "t-9", outcome="failed", success=False, completed_at=T0)
    assert [given for _, _, given in standin.state.calls] == [
        {"session_id": "s", "trace_id": "t-9", "started_at": T0},
        {"thought": "look", "action": None, "observation": None, "step_id": "s-9", "created_at": T0},
        {"result": None, "status": "error", "duration_ms": 3, "error": "down", "tool_call_id": "c-9", "created_at": T0},
        {"outcome": "failed", "success": False, "completed_at": T0},
    ]


async def test_the_tools_pass_what_their_arguments_hold_and_no_id():
    from neo4j_agent_memory.tools import call_tool
    from protocol_doubles import AsyncStandIn

    standin = AsyncStandIn()
    trace = await call_tool(standin, ALICE, "memory_start_trace", {"task": "book"})
    step = await call_tool(standin, ALICE, "memory_add_step", {"trace_id": trace["trace_id"], "thought": "try"})
    await call_tool(standin, ALICE, "memory_record_tool_call", {"step_id": step["step_id"], "tool_name": "book",
                                                                "status": "failure", "result": "full"})
    tool_call = standin.state.calls[2][2]
    assert (tool_call["status"], tool_call["result"], tool_call["tool_call_id"]) == ("failure", "full", None)
    assert standin.state.calls[1][2]["thought"] == "try" and standin.state.calls[0][2]["trace_id"] is None
