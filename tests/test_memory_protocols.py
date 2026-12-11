"""The `MemoryAPI` protocols: the core satisfies them, a stand-in with only their calls satisfies
them, and a memory missing a call does not."""

from __future__ import annotations

import inspect
import sys
from typing import Any

import pytest

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory import api
from neo4j_agent_memory.memory import ReasoningMemory, ShortTermMemory
from sync_support import BACKENDS, AsyncStandIn, SyncStandIn, sync_memory

PAIRS = [
    (api.MemoryAPI, Memory),
    (api.ShortTermAPI, ShortTermMemory),
    (api.ReasoningAPI, ReasoningMemory),
    (api.SyncMemoryAPI, Memory),
    (api.SyncShortTermAPI, ShortTermMemory),
    (api.SyncReasoningAPI, ReasoningMemory),
]


def methods(protocol: type) -> list[str]:
    return [name for name, value in vars(protocol).items() if inspect.isfunction(value) and not name.startswith("_")]


def same_parameters(protocol_fn: Any, core_fn: Any) -> list[str]:
    """Differences between two signatures, ignoring annotations and the protocol's `...` defaults."""
    a = {k: v for k, v in inspect.signature(protocol_fn).parameters.items() if k != "self"}
    b = {k: v for k, v in inspect.signature(core_fn).parameters.items() if k != "self"}
    out = []
    if list(a) != list(b):
        out.append(f"names {list(a)} != {list(b)}")
    for name in set(a) & set(b):
        pa, pb = a[name], b[name]
        if pa.kind != pb.kind:
            out.append(f"{name}: kind {pa.kind} != {pb.kind}")
        if pa.default is not Ellipsis and pa.default != pb.default:
            out.append(f"{name}: default {pa.default!r} != {pb.default!r}")
    return out


@pytest.mark.parametrize("kind", BACKENDS)
def test_the_core_satisfies_it(kind, tmp_path):
    sync = sync_memory(kind, tmp_path)
    try:
        memory = sync.memory
        assert isinstance(memory, api.MemoryAPI)
        assert isinstance(memory.short_term, api.ShortTermAPI) and isinstance(memory.reasoning, api.ReasoningAPI)
        assert isinstance(sync, api.SyncMemoryAPI)
        assert isinstance(sync.short_term, api.SyncShortTermAPI) and isinstance(sync.reasoning, api.SyncReasoningAPI)
    finally:
        sync.close()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="relies on isinstance behaviour from Python 3.12: before it, a "
                    "runtime-checkable protocol also sees members supplied by __getattr__")
def test_runtime_checks_see_only_real_attributes():
    """Why the facade's namespaces are real attributes (review finding of 2026-11-27):
    a member supplied by __getattr__ is invisible to isinstance on Python 3.12+."""

    class ViaGetattr:
        def __getattr__(self, name):
            if name == "get_conversation":
                return lambda scope, *, limit=None: None
            raise AttributeError(name)

    assert not isinstance(ViaGetattr(), api.SyncShortTermAPI)


async def test_the_stand_in_refuses_another_users_step():
    """The double refuses a cross-scope write at every trace call, as the real store does."""
    from neo4j_agent_memory.errors import NotFoundError

    standin = AsyncStandIn()
    mine = Scope("u1", conversation_id="c1")
    step = await standin.reasoning.add_step(mine, (await standin.reasoning.start_trace(mine, "task")).id)
    with pytest.raises(NotFoundError):
        await standin.reasoning.record_tool_call(Scope("u2", conversation_id="c2"), step.id, "tool", {})
    await standin.reasoning.record_tool_call(mine, step.id, "tool", {})


def test_the_top_level_calls_are_these():
    expected = ["remember", "search", "context", "recall_traces", "forget"]
    assert methods(api.MemoryAPI) == methods(api.SyncMemoryAPI) == expected


def test_an_implementation_without_recall_traces_satisfies_neither_protocol():
    def without_recall_traces(cls: type) -> Any:
        namespace = {k: v for k, v in vars(cls).items() if k not in ("recall_traces", "__dict__", "__weakref__")}
        return type(f"Old{cls.__name__}", (), namespace)()

    assert isinstance(AsyncStandIn(), api.MemoryAPI) and isinstance(SyncStandIn(), api.SyncMemoryAPI)
    assert not isinstance(without_recall_traces(AsyncStandIn), api.MemoryAPI)
    assert not isinstance(without_recall_traces(SyncStandIn), api.SyncMemoryAPI)


@pytest.mark.parametrize("protocol, core", PAIRS, ids=lambda x: getattr(x, "__name__", str(x)))
def test_no_drift(protocol, core):
    assert methods(protocol), protocol
    for name in methods(protocol):
        diff = same_parameters(getattr(protocol, name), getattr(core, name))
        assert not diff, (protocol.__name__, name, diff)
        is_async = inspect.iscoroutinefunction(getattr(protocol, name))
        assert is_async == (not protocol.__name__.startswith("Sync")), (protocol.__name__, name)
        assert inspect.iscoroutinefunction(getattr(core, name))


def test_the_facades_methods_keep_the_cores_signatures(tmp_path):
    sync = sync_memory("relate", tmp_path, setup=False)
    try:
        for protocol, target in ((api.SyncMemoryAPI, sync), (api.SyncShortTermAPI, sync.short_term),
                                 (api.SyncReasoningAPI, sync.reasoning)):
            for name in methods(protocol):
                fn = getattr(target, name)
                assert not inspect.iscoroutinefunction(fn), name
                diff = same_parameters(getattr(protocol, name), fn)
                assert not diff, (protocol.__name__, name, diff)
    finally:
        sync.close()


def test_the_helpers(tmp_path):
    sync = sync_memory("relate", tmp_path, setup=False)
    try:
        api._require_sync(sync, "X")
        api._require_async(sync.memory, "X")
        with pytest.raises(TypeError, match="X needs a synchronous memory: wrap the async Memory"):
            api._require_sync(sync.memory, "X")
        with pytest.raises(TypeError, match="X needs an asynchronous memory"):
            api._require_async(sync, "X")
        with pytest.raises(TypeError):
            api._require_sync(object(), "X")
    finally:
        sync.close()


async def test_a_stand_in_satisfies_it():
    """The structural proof that an SDK returning its own objects, with only the attributes
    the protocol promises, works with the tools and the decorator."""
    from neo4j_agent_memory.tools import call_tool, call_tool_sync
    from neo4j_agent_memory.tracing import tool, traced

    standin, sync_standin = AsyncStandIn(), SyncStandIn()
    assert isinstance(standin, api.MemoryAPI) and isinstance(sync_standin, api.SyncMemoryAPI)
    scope = Scope("u1", conversation_id="c1")
    assert (await call_tool(standin, scope, "memory_remember", {"note": "The dentist is Dr Ito."}))["stored"] is True
    found = await call_tool(standin, scope, "memory_search", {"query": "dentist"})
    assert [r["text"] for r in found["results"]] == ["[2026-11-27, assistant] The dentist is Dr Ito."]
    assert found["unavailable"] == ["fact fulltext: no statement layer"]
    assert "Ito" in (await call_tool(standin, scope, "memory_context", {"question": "Who is the dentist?"}))["context"]
    other = AsyncStandIn()
    await other.reasoning.start_trace(scope, "Book the dentist")
    assert await call_tool(other, scope, "memory_recall_traces", {"task": "dentist appointment", "limit": 1}) == {
        "context": "Past run: Book the dentist", "unavailable": ["trace vector: no trace search"]}
    call_tool_sync(sync_standin, scope, "memory_remember", {"note": "Budget is 6200."})
    assert call_tool_sync(sync_standin, scope, "memory_search", {"query": "budget"})["results"]

    @tool
    async def lookup(city: str) -> str:
        return "sunny"

    @traced(standin, scope)
    async def answer(question: str) -> str:
        return await lookup("Lisbon")

    assert await answer("Weather?") == "sunny"
    assert [c[0] for c in standin.state.calls] == ["start_trace", "add_step", "record_tool_call", "complete_trace"]


def test_import_cost():
    import json
    import subprocess
    import sys

    script = ("import sys, json; import neo4j_agent_memory.api; "
              "print(json.dumps([m for m in ('neo4j', 'neo4j_graphrag', 'graphdatascience', 'relate') if m in sys.modules]))")
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
