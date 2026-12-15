"""The synchronous facade over an async `Memory`, on both backends.

The tests are plain functions: the facade is for callers with no event loop, and its store is
opened by `sync_support.fresh_store` so that no other loop has used it."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from typing import Any

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import (
    Conversation,
    Entity,
    Fact,
    FlushResult,
    Memory,
    Message,
    NotFoundError,
    Scope,
    SearchResult,
    Step,
    StoreError,
    ToolCall,
    Trace,
)
from neo4j_agent_memory.stores import Neo4jStore
from neo4j_agent_memory.sync import SyncMemory
from sync_support import BACKENDS, CONFIG, fresh_store, sync_memory

S = Scope("u1", conversation_id="c1")
U = Scope("u1")


@pytest.fixture(params=BACKENDS)
def kind(request):
    return request.param


@pytest.fixture
def sync(kind, tmp_path):
    memory = sync_memory(kind, tmp_path)
    try:
        yield memory
    finally:
        memory.close()


def test_every_top_level_verb(sync):
    status = sync.setup()  # a second setup verifies the store
    assert status is not None
    stored = sync.remember(S, [{"role": "user", "content": "My budget is now $6,200."},
                               {"role": "assistant", "content": "Noted the budget."}])
    assert [type(m) for m in stored] == [Message, Message] and [m.content for m in stored][0].startswith("My budget")
    found = sync.search("budget", U)
    assert isinstance(found, SearchResult) and {h.id for h in found.hits} == {m.id for m in stored}
    # The same call awaited directly on the wrapped Memory, on the facade's own loop, agrees.
    direct = sync._call(sync.memory.search, "budget", U)
    assert [(h.kind, h.id) for h in direct.hits] == [(h.kind, h.id) for h in found.hits]
    assert [(l.kind, l.leg, l.status) for l in direct.legs] == [(l.kind, l.leg, l.status) for l in found.legs]
    ctx = sync.context("What is my budget?", U)
    assert "6,200" in ctx.text and set(ctx.sources) <= {m.id for m in stored}
    assert sync.context("What is my budget?", U, 5).tokens <= ctx.tokens
    assert sync.recall_procedures("budget", U).sections == ()
    assert sync.flush() == FlushResult((), 0, 0)  # every stage off
    assert sync.learn(U) == FlushResult((), 0, 0)  # learn off
    assert sync.forget(S) is None
    assert sync.short_term.get_conversation(S) is None


def test_every_coroutine_verb_of_memory_is_written_out_with_its_signature():
    """Each public coroutine method of `Memory` is an explicit method of the facade with the same
    parameters, not only reachable through `__getattr__`; `recall_traces` (ADR 0143) included."""
    verbs = [n for n, f in inspect.getmembers(Memory) if not n.startswith("_") and inspect.iscoroutinefunction(f)]
    assert "recall_traces" in verbs
    for name in verbs:
        assert name in vars(SyncMemory), name
        mine = inspect.signature(vars(SyncMemory)[name]).parameters.values()
        theirs = inspect.signature(getattr(Memory, name)).parameters.values()
        assert [(p.name, p.kind, p.default) for p in mine] == [(p.name, p.kind, p.default) for p in theirs], name


class _NoDatabase:
    """A GraphStore that is never called: the test below only builds a Memory and its facade."""

    async def read(self, cypher, params):
        raise AssertionError("not called")

    async def write(self, cypher, params):
        raise AssertionError("not called")

    async def write_batch(self, ops):
        raise AssertionError("not called")

    async def close(self):
        return None


def _public_coroutine_methods(obj: Any) -> set[str]:
    return {n for n in dir(obj) if not n.startswith("_") and inspect.iscoroutinefunction(getattr(obj, n, None))}


_WORKBENCH_NAMES = {"agents", "curation", "ontologies", "review", "run_sets", "runs", "skills", "slices", "verdicts"}


@pytest.mark.parametrize("enabled, curation, local, outbox, disabled", (
    (False, False, False, False, (_WORKBENCH_NAMES - {"review"}) | {"outbox"}),
    (True, False, False, False, {"curation", "outbox"}),
    (True, True, False, False, {"outbox"}),
    (True, False, True, False, {"curation", "outbox"}),
    (True, False, True, True, {"curation"}),
))
def test_every_namespace_of_memory_is_wrapped_by_the_facade(enabled, curation, local, outbox, disabled):
    """Each namespace object of `Memory` is a real attribute of the facade whose coroutine methods
    are synchronous (ADR 0109, point 2). The facade's list of
    namespaces (`_NAMESPACES` in sync.py) is kept by hand, and `memory.retention` (ADR 0114) was
    missing from it at an earlier merge; the test above catches a missing top-level verb but not a
    missing namespace, which `__getattr__` would hand back raw, its calls returning coroutines.

    A namespace is recognised by how `Memory` builds them (`ShortTermMemory(self)` and the rest):
    a public, non-callable attribute of a constructed `Memory` whose value holds a reference back
    to that `Memory`. The collaborators a caller hands in (the store, embedder, LLM, caller) never
    hold one, and the facade returns those as they are. No list of names is written here."""
    from neo4j_agent_memory.sync import _SyncNamespace

    from neo4j_agent_memory import ConfigError
    memory = Memory(_NoDatabase(), config=CONFIG.with_values({
        "agents.enabled": enabled, "curation.enabled": curation,
        "local.enabled": local, "outbox.enabled": outbox,
    }))
    namespaces, unavailable = set(), set()
    for name in dir(memory):
        if name.startswith("_"):
            continue
        try:
            value = getattr(memory, name)
        except ConfigError:
            unavailable.add(name)
            continue
        if callable(value) or not hasattr(value, "__dict__"):
            continue
        if any(held is memory for held in vars(value).values()):
            namespaces.add(name)
    assert unavailable == disabled
    assert namespaces, "no namespace recognised: the test would pass vacuously"
    sync = SyncMemory(memory, owns_memory=False)
    try:
        wrapped = {name for name, value in vars(sync).items() if isinstance(value, _SyncNamespace)}
        assert wrapped == namespaces, f"Memory's namespaces {sorted(namespaces)}, the facade wraps {sorted(wrapped)}"
        for name in sorted(namespaces):
            verbs = _public_coroutine_methods(getattr(memory, name))
            assert verbs, f"{name} has no coroutine method"
            for verb in verbs:
                assert verb in vars(vars(sync)[name]), f"{name}.{verb}"
                assert not inspect.iscoroutinefunction(vars(vars(sync)[name])[verb]), f"{name}.{verb}"
    finally:
        sync.close()


class _OneAxis:
    """Every text on one axis: any completed trace is the nearest past run."""

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (DIM - 1)


def test_recall_traces(kind, tmp_path):
    """`recall_traces` through the facade returns what the async call returns on the same store."""
    sync = sync_memory(kind, tmp_path, embedder=_OneAxis())
    try:
        trace = sync.reasoning.start_trace(S, "plan the budget")
        sync.reasoning.complete_trace(S, trace.id, outcome="planned", success=True)
        found = sync.recall_traces("budget plan", U, k=2, char_budget=80)
        direct = sync._call(sync.memory.recall_traces, "budget plan", U, 2, 80)
    finally:
        sync.close()
    assert "plan the budget" in found.text and [s.name for s in found.sections] == ["traces"]
    assert type(found) is type(direct) and found.text == direct.text
    assert [s.name for s in found.sections] == [s.name for s in direct.sections]
    assert [(l.kind, l.leg, l.status) for l in found.legs] == [(l.kind, l.leg, l.status) for l in direct.legs]


def test_the_namespaces(sync):
    message = sync.short_term.add_message(S, "user", "Hello there")
    conversation = sync.short_term.get_conversation(S)
    assert isinstance(conversation, Conversation) and [m.id for m in conversation.messages] == [message.id]
    entity = sync.long_term.add_entity(U, "Acme", "organization")
    fact = sync.long_term.add_fact(S, "Acme", "LOCATED_IN", "Rome")
    assert isinstance(entity, Entity) and isinstance(fact, Fact)
    trace = sync.reasoning.start_trace(S, "plan the trip")
    step = sync.reasoning.add_step(S, trace.id, thought="think")
    call = sync.reasoning.record_tool_call(S, step.id, "calc", {"x": 1}, result={"y": 2})
    done = sync.reasoning.complete_trace(S, trace.id, outcome="planned", success=True)
    assert isinstance(trace, Trace) and isinstance(step, Step) and isinstance(call, ToolCall) and done.success is True
    full = sync.reasoning.get_trace_with_steps(S, trace.id)
    assert [s.id for s in full.steps] == [step.id] and full.steps[0].tool_calls[0].arguments == {"x": 1}
    # Non-coroutine attributes are returned as they are; the methods are real attributes.
    assert sync.config is sync.memory.config and sync.read_only is False
    assert "start_trace" in vars(sync.reasoning) and "short_term" in vars(sync)
    assert sync.reasoning.start_trace.__name__ == "start_trace"


def test_the_retention_namespace(sync):
    """`memory.retention` (ADR 0114) is offered like the other namespaces: its coroutine methods
    synchronous, as real attributes (ADR 0109, point 2)."""
    message = sync.short_term.add_message(S, "user", "Hello there")
    assert "retention" in vars(sync) and "archived" in vars(sync.retention)
    assert sync.retention.archived(U) == []
    assert sync.retention.reinstate(U, [message.id]) == 1
    assert [(r.id, r.state, r.policy) for r in sync.retention.archived(U, states=("kept",))] == [
        (message.id, "kept", "caller")]
    assert sync.retention.release(U, [message.id]) == 1
    assert sync.retention.archived(U, states=("kept",)) == []
    assert sync.retention.clear(U) == 0


def test_called_from_inside_a_running_loop(sync):
    async def main() -> tuple[Any, Any]:
        stored = sync.remember(S, [{"role": "user", "content": "The dentist is Dr Ito."}])  # blocks this loop
        return stored, sync.search("dentist", U)

    stored, found = asyncio.run(main())
    assert [h.id for h in found.hits] == [stored[0].id]


def test_a_call_from_its_own_loop_thread_is_refused(sync):
    async def inside() -> Any:
        return sync.search("anything", U)

    future = asyncio.run_coroutine_threadsafe(inside(), sync._loop)
    with pytest.raises(RuntimeError, match="its own event loop thread"):
        future.result(timeout=5)
    assert sync.search("anything", U).hits == ()  # still answering


def test_many_threads(sync):
    errors: list[BaseException] = []

    def work(n: int) -> None:
        scope = Scope("u1", conversation_id=f"c-{n}")
        try:
            for i in range(25):
                sync.remember(scope, [{"role": "user", "content": f"thread {n} message {i}"}])
            sync.search(f"thread {n}", U)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    for n in range(8):
        conversation = sync.short_term.get_conversation(Scope("u1", conversation_id=f"c-{n}"))
        assert [m.content for m in conversation.messages] == [f"thread {n} message {i}" for i in range(25)]


def test_flush_and_forget_from_two_threads(kind, tmp_path):
    """Documents the behaviour rather than proving it: with one loop there is one flush
    lock, and a flush and a forget from two threads never overlap. Two locks would fail
    only intermittently. Kept for regressions."""
    from write_fakes import ScriptedLLM, distill_reply

    config = CONFIG.with_values({"distill.enabled": True})
    with sync_memory(kind, tmp_path, config=config, llm=ScriptedLLM(distill_reply)) as sync:
        for n in range(3):
            sync.remember(Scope("u1", conversation_id=f"c{n}"), [{"role": "user", "content": "My budget is $6,200."}])
        errors: list[BaseException] = []

        def run(fn: Any) -> None:
            try:
                fn()
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        flushing = threading.Thread(target=run, args=(sync.flush,))
        forgetting = threading.Thread(target=run, args=(lambda: sync.forget(U),))
        flushing.start()
        forgetting.start()
        flushing.join()
        forgetting.join()
        assert errors == []
        sync.forget(U)  # whichever ran first, the user is gone afterwards
        rows = sync._call(sync.memory.store.read, "MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n", {})
        assert rows == [{"n": 0}]


class SlowStore:
    """A store whose reads sleep while `delay` is set."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.delay = inner, 1.0

    async def read(self, cypher, params):
        await asyncio.sleep(self.delay)
        return await self.inner.read(cypher, params)

    async def write(self, cypher, params):
        return await self.inner.write(cypher, params)

    async def write_batch(self, ops):
        return await self.inner.write_batch(ops)

    async def close(self):
        return await self.inner.close()


def test_a_timeout(kind, tmp_path):
    slow = SlowStore(fresh_store(kind, tmp_path))
    slow.delay = 0
    sync = SyncMemory(Memory(slow, config=CONFIG), timeout=0.05)
    try:
        sync._timeout = None
        sync.setup()
        sync._timeout = 0.05
        slow.delay = 1.0
        with pytest.raises(TimeoutError, match="did not finish within 0.05 s"):
            sync.search("budget", U)
        slow.delay = 0
        time.sleep(1.1)  # let the abandoned read finish
        sync._timeout = None  # a real search on Neo4j can take longer than 0.05 s
        assert sync.search("budget", U).hits == ()  # the facade still works after a timeout
    finally:
        sync._timeout = None
        sync.close()


def test_errors_keep_their_types(sync):
    with pytest.raises(NotFoundError):
        sync.reasoning.add_step(S, "no-such-trace")
    with pytest.raises(ValueError, match="role must be one of"):
        sync.remember(S, [{"role": "robot", "content": "hi"}])
    # A coroutine's own TimeoutError is its own, not the facade's timeout.
    async def times_out() -> None:
        raise TimeoutError("its own")

    with pytest.raises(TimeoutError, match="its own"):
        sync._call(times_out)


def test_closing(kind, tmp_path):
    sync = sync_memory(kind, tmp_path)
    store, thread = sync.memory.store, sync._thread
    sync.close()
    assert not thread.is_alive() and sync.closed
    sync.close()  # idempotent
    with pytest.raises(StoreError):
        sync.search("x", U)
    with pytest.raises(StoreError):
        asyncio.run(store.read("RETURN 1 AS n", {}))  # the store was closed
    with pytest.raises(ZeroDivisionError):
        with sync_memory(kind, tmp_path, setup=False) as inner:
            raise ZeroDivisionError
    assert inner.closed and not inner._thread.is_alive()


def test_owns_memory_false_leaves_the_store_open(tmp_path):
    memory = Memory(fresh_store("relate", tmp_path), config=CONFIG)
    with SyncMemory(memory, owns_memory=False) as sync:
        sync.setup()
    assert asyncio.run(memory.store.read("RETURN 1 AS n", {})) == [{"n": 1}]
    asyncio.run(memory.close())


def test_the_coroutine_is_made_on_the_facades_loop(tmp_path):
    class Eager:
        """`search` reads the running loop before returning an awaitable."""

        def search(self, query, scope, **options):
            loop = asyncio.get_running_loop()

            async def result():
                return loop

            return result()

        async def close(self):
            return None

    sync = SyncMemory(Eager())
    try:
        assert sync.search("q", U) is sync._loop
    finally:
        sync.close()


def test_a_bad_timeout_is_refused():
    with pytest.raises(ValueError):
        SyncMemory(object(), timeout=0)


def test_an_unconstructed_facade_raises_attribute_error():
    # copy, unpickle or a failed constructor leave _memory unset: hasattr() must work.
    import copy

    from neo4j_agent_memory.sync import _SyncNamespace

    bare = object.__new__(SyncMemory)
    with pytest.raises(AttributeError):
        bare.config  # noqa: B018
    assert not hasattr(bare, "store")
    assert not hasattr(object.__new__(_SyncNamespace), "get_conversation")
    assert isinstance(copy.copy(bare), SyncMemory)


def test_neo4j_driver_stays_on_one_loop(tmp_path):
    sync = sync_memory("neo4j", tmp_path)
    try:
        errors: list[BaseException] = []

        def use(n: int) -> None:
            try:
                sync.remember(Scope("u1", conversation_id=f"c{n}"), [{"role": "user", "content": f"turn {n}"}])
                sync.search("turn", U)
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        for n in range(2):
            thread = threading.Thread(target=use, args=(n,))
            thread.start()
            thread.join()

        async def inside() -> None:
            use(2)

        asyncio.run(inside())
        assert errors == []
        assert len(sync.search("turn", U).hits) == 3
    finally:
        sync.close()


def test_asyncio_run_per_call_is_what_the_facade_avoids(tmp_path):
    """The failure the facade exists for: a Neo4jStore driven by asyncio.run per call."""
    from conftest import neo4j_unreachable

    if neo4j_unreachable():
        pytest.skip("Neo4j is unreachable")
    from sync_support import wipe_neo4j_sync

    wipe_neo4j_sync()
    memory = Memory(Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE), config=CONFIG)
    asyncio.run(memory.setup())
    failed = None
    try:
        for _ in range(3):
            asyncio.run(memory.search("anything", U))
    except Exception as error:  # noqa: BLE001 - what the driver raises varies by release
        failed = error
    finally:
        try:
            asyncio.run(memory.close())
        except Exception:  # noqa: BLE001
            pass
    if failed is None:
        pytest.skip("this driver release tolerated asyncio.run per call here; the facade's test above still runs")
    assert "loop" in str(failed).lower() or isinstance(failed, RuntimeError)


def test_session_uses_the_facades_loop_and_lifetime(sync):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user
    from neo4j_agent_memory.sync import SyncMemorySession

    session = sync.session(SessionContext("c1", "u1", "", sync.memory.origin, Principal("u1", "human"), grants_user("u1")))
    assert isinstance(session, SyncMemorySession)
    assert not hasattr(session, "close") and not hasattr(session, "setup")
    [stored] = session.remember([{"role": "user", "content": "Lisbon"}])
    assert session.short_term.get_conversation().messages[0].id == stored.id
    assert session.search("Lisbon").hits[0].id == stored.id
    with pytest.raises(ValueError, match="scope"):
        session.forget(scope=Scope("u1"))
    sync.close()
    with pytest.raises(StoreError):
        session.forget()


@pytest.mark.parametrize("enabled", [False, True])
def test_session_slices_are_lazy_and_run_on_the_facade(tmp_path, monkeypatch, enabled):
    from neo4j_agent_memory import ConfigError, Principal, SessionContext
    from neo4j_agent_memory.session import MemorySession
    from neo4j_agent_memory.spaces import grants_user_agent

    access = []
    slices = MemorySession.slices

    def observed(session):
        access.append(session)
        return slices.fget(session)

    monkeypatch.setattr(MemorySession, "slices", property(observed))
    config = CONFIG.with_values({"agents.enabled": enabled})
    with sync_memory("relate", tmp_path, config=config) as sync:
        session = sync.session(SessionContext("c1", "u1", "desk", sync.memory.origin, Principal("desk", "agent"),
                                              grants_user_agent("u1", "desk")))
        [message] = session.remember([{"role": "user", "content": "trip"}])
        assert session.short_term.get_conversation().messages == (message,)
        assert not access
        if not enabled:
            with pytest.raises(ConfigError, match="agents.enabled"):
                _ = session.slices
            assert len(access) == 1
            return
        exported = session.slices
        assert len(access) == 1 and not inspect.iscoroutinefunction(exported.export)
        path = tmp_path / "sync.jsonl"
        info = exported.export(users=["u1"], path=path)
        assert info.agent_id == "desk" and info.users == ("u1",)
        with sync_memory("relate", tmp_path, name="cache", config=config.with_values({
            "local.enabled": True, "outbox.enabled": True,
        })) as local:
            assert local.slices.apply(path) == info
            scope = Scope("u1", "c1", agent_id="desk")
            assert local.short_term.get_conversation(scope).messages == (message,)
            assert local.outbox.rejected() == []
    with pytest.raises(StoreError, match="closed"):
        exported.export(path=path)
