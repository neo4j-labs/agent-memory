"""The Traces section of `Memory.context()`, on both backends: what it renders, its budget, and the
recall it prepares."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from conftest import DIM, _neo4j_schema, axis, open_neo4j, open_store
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope, setup
from neo4j_agent_memory.context import ContextConfig, render_trace, steps_that_mattered

T0 = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
ON = BASE.with_values({"context.traces": True})
QUERY = "move my booking"


@pytest.fixture(scope="module")
def _retained_neo4j_schema():
    snapshot = None

    async def get():
        nonlocal snapshot
        if snapshot is None:
            # Capture a cold schema using the same settings as the trace tests.
            seed = await open_neo4j()
            try:
                await setup(seed, BASE)
                snapshot = await _neo4j_schema(seed)
            finally:
                await seed.close()
        return snapshot

    return get


@pytest.fixture(params=["neo4j", "relate"])
async def store(request, tmp_path, _retained_neo4j_schema):
    schema = await _retained_neo4j_schema() if request.param == "neo4j" else None
    async with open_store(request.param, tmp_path, reuse_schema=schema) as backend:
        yield backend


class Embedder:
    """The query and 'booking' tasks near axis 0, ranked by how far they tilt away; anything else on axis 5."""

    def embed_query(self, text: str) -> list[float]:
        if text == QUERY:
            return axis(0)
        if "booking" in text:
            return axis(0, tilt=0.1 * (1 + text.count("!")))
        return axis(5)


async def make(store, cfg=ON):
    ticks = iter(range(100000))
    memory = Memory(store, Embedder(), cfg, clock=lambda: T0 + timedelta(seconds=next(ticks)))
    await memory.setup()
    return memory


async def trace(memory, user, conversation, task, tools, *, success=True, outcome="Moved.", complete=True):
    scope = Scope(user, conversation_id=conversation)
    t = await memory.reasoning.start_trace(scope, task)
    for tool in tools:
        step = await memory.reasoning.add_step(scope, t.id, action=f"Called {tool}")
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"day": "fri"}, result={"ok": True})
    if complete:
        await memory.reasoning.complete_trace(scope, t.id, outcome=outcome, success=success)
    return t.id


def lines(context):
    section = context.section("traces")
    return [] if section is None else list(section.lines)


async def test_a_similar_completed_trace_is_shown_and_a_running_one_never(store):
    memory = await make(store)
    shown = await trace(memory, "u1", "c1", "Move the booking!", ["find_booking", "move_booking"])
    await trace(memory, "u1", "c2", "Move the booking", ["find_booking"], complete=False)
    context = await memory.context(QUERY, Scope("u1"))
    [line] = lines(context)
    assert line.kind == "trace" and line.whole and line.sources[0] == shown and len(line.sources) == 3
    assert line.text == ('Past run (succeeded): Move the booking! Steps: 1. Called find_booking [find_booking({"day":"fri"}) '
                         '-> success: {"ok":true}]; 2. Called move_booking [move_booking({"day":"fri"}) -> success: '
                         '{"ok":true}]. Tools used: find_booking, move_booking. Outcome: Moved.')
    assert [s.name for s in context.sections][0] == "traces"  # before the excerpts


async def test_successful_first_then_not_recorded_then_a_warning(store):
    memory = await make(store)
    unknown = await trace(memory, "u1", "c1", "booking", ["a"], success=None)
    good = await trace(memory, "u1", "c2", "booking!!!!", ["b"], success=True)
    bad = await trace(memory, "u1", "c3", "booking!", ["c"], success=False, outcome="It failed.")
    other = await trace(memory, "u1", "c4", "booking!!", ["d"], success=False)
    found = lines(await memory.context(QUERY, Scope("u1")))
    assert [l.sources[0] for l in found[:2]] == [good, unknown]
    assert found[2].sources[0] in {bad, other}  # the two failed runs' fulltext ranks decide the warning
    assert found[1].text.startswith("Past run (outcome not recorded): ")
    assert found[2].text.startswith("Warning, a similar past run failed: ")
    omitted = await make(store, ON.with_values({"context.traces_failed": "omit"}))
    assert [l.sources[0] for l in lines(await omitted.context(QUERY, Scope("u1")))] == [good, unknown]
    two = await make(store, ON.with_values({"context.traces_warnings": 2}))
    assert len(lines(await two.context(QUERY, Scope("u1")))) == 4


@pytest.mark.parametrize("success", [True, None])
async def test_a_cut_run_stops_the_section_before_a_shorter_warning(store, success):
    memory = await make(store)
    scope = Scope("u1")
    failed = await trace(memory, "u1", "c1", "booking", [], success=False, outcome="Failed.")
    alone = await memory.context(QUERY, scope, token_budget=120)
    assert [line.sources[0] for line in lines(alone)] == [failed] and alone.tokens <= 120
    run = await trace(memory, "u1", "c2", "booking", ["find_booking", "move_booking"], success=success)
    tight = await memory.context(QUERY, scope, token_budget=120)
    assert tight.section("traces") is None and tight.tokens <= 120
    # The same cut from the remaining global budget, with room in the Traces share.
    reserved = await make(store, ON.with_values({"context.traces_share": 1.0, "context.excerpts_share": 0.7}))
    tight = await reserved.context(QUERY, scope, token_budget=120)
    assert tight.section("traces") is None and tight.tokens <= 120
    roomy = await memory.context(QUERY, scope, token_budget=2000)
    assert [line.sources[0] for line in lines(roomy)] == [run, failed] and roomy.tokens <= 2000


async def test_a_trace_count_limit_still_allows_a_warning(store):
    memory = await make(store, ON.with_values({"context.traces_max": 1}))
    run = await trace(memory, "u1", "c1", "booking", ["find"])
    await trace(memory, "u1", "c2", "booking", ["move"], success=None)
    failed = await trace(memory, "u1", "c3", "booking", [], success=False)
    context = await memory.context(QUERY, Scope("u1"), token_budget=2000)
    assert [line.sources[0] for line in lines(context)] == [run, failed] and context.tokens <= 2000


async def test_a_trace_with_the_same_tool_chain_is_skipped_with_dedupe(store):
    memory = await make(store)
    first = await trace(memory, "u1", "c1", "booking", ["a", "b"])
    await trace(memory, "u1", "c2", "booking!", ["a", "b"])
    assert [l.sources[0] for l in lines(await memory.context(QUERY, Scope("u1")))] == [first]
    kept = await make(store, ON.with_values({"context.traces_dedupe": False}))
    assert len(lines(await kept.context(QUERY, Scope("u1")))) == 2


def test_the_steps_that_mattered():
    def step(i, tool=None, action="act"):
        return {"id": f"s{i}", "actionTaken": action, "toolCalls": [{"toolName": tool}] if tool else []}

    steps = [step(1, "a"), step(2, "b"), step(3, "a"), step(4), step(5, None, None), step(6, "c")]
    assert [s["id"] for s in steps_that_mattered(steps, 10)] == ["s1", "s2", "s3", "s4", "s6"]
    assert [s["id"] for s in steps_that_mattered(steps, 4)] == ["s2", "s3", "s6"]  # last per tool, and the last step
    assert [s["id"] for s in steps_that_mattered(steps, 2)] == ["s3", "s6"]


def test_traces_chars_cuts_a_line():
    trace_row = {"task": "t " * 300, "outcome": "o " * 300, "success": True}
    steps = [{"id": f"s{i}", "actionTaken": "x" * 100, "toolCalls": []} for i in range(5)]
    text, shown, whole = render_trace(trace_row, steps, ContextConfig(traces_chars=300))
    assert len(text) <= 300 and not whole and len(shown) == 1


async def test_the_budget_share_bounds_the_section(store):
    memory = await make(store, ON.with_values({"context.token_budget": 400, "context.traces_share": 0.2}))
    for i in range(3):
        await trace(memory, "u1", f"c{i}", "booking" + "!" * i, [f"tool{i}"])
    context = await memory.context(QUERY, Scope("u1"))
    assert 1 <= len(lines(context)) < 3
    assert sum(len(l.text) for l in lines(context)) <= 400 * 0.2 * 4 + 10


async def test_scope_isolation(store):
    memory = await make(store)
    mine = await trace(memory, "u1", "c1", "booking", ["a"])
    await trace(memory, "u2", "c2", "booking!", ["b"])
    shared = await trace(memory, "", "c3", "booking!!", ["c"])
    assert [l.sources[0] for l in lines(await memory.context(QUERY, Scope("u1", conversation_id="other")))] == [mine]
    assert [l.sources[0] for l in lines(await memory.context(QUERY, Scope("")))] == [shared]


async def test_no_embedder_finds_a_trace_by_keywords(store):
    """context()'s trace fulltext leg runs without an embedder."""
    memory = await make(store)
    shown = await trace(memory, "u1", "c1", "booking", ["a"])
    plain = Memory(store, None, ON)
    context = await plain.context(QUERY, Scope("u1"))
    assert [line.sources[0] for line in lines(context)] == [shown]
    reports = {(l.leg, l.status) for l in context.legs if l.kind == "trace"}
    assert reports == {("vector", "skipped"), ("fulltext", "ran")}


async def test_off_or_on_with_nothing_stored_is_the_same_context(store):
    memory = await make(store)
    await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "please move my booking"}])
    on = await memory.context(QUERY, Scope("u1"))
    off = await Memory(store, Embedder(), BASE).context(QUERY, Scope("u1"))
    assert on.text == off.text and [s.name for s in on.sections] == [s.name for s in off.sections]
    assert not [l for l in off.legs if l.kind == "trace"]


def test_a_tool_call_with_no_name_is_shown_as_unknown():
    """Decided 2026-12-06: a call stored with no tool name shows `unknown(...)`, not `None(...)`."""
    trace = {"id": "t1", "task": "Move my booking", "success": True, "outcome": "Moved."}
    for name in (None, ""):
        steps = [{"id": "s1", "actionTaken": "look up", "toolCalls": [{"toolName": name, "input": {"ref": 1}, "status": "success"}]}]
        line, _, _ = render_trace(trace, steps, ContextConfig())
        assert "[unknown({\"ref\":1}) -> success]" in line and "None(" not in line, line
    named = [{"id": "s1", "actionTaken": "look up", "toolCalls": [{"toolName": "find", "input": {"ref": 1}, "status": "success"}]}]
    assert "[find({\"ref\":1}) -> success]" in render_trace(trace, named, ContextConfig())[0]


def test_a_judged_failure_given_to_the_single_trace_renderer_is_named_failed():
    """Decided 2026-12-06: `trace_lines` shows a judged failure only as a warning, so no public path
    changes; a direct caller of `render_trace` now reads that it failed, not that a model could not tell."""
    steps = [{"id": "s1", "actionTaken": "look up", "toolCalls": []}]
    lines = {verdict: render_trace({"id": "t1", "task": "Move my booking", "success": None, "judgedVerdict": verdict},
                                   steps, ContextConfig(), True)[0]
             for verdict in ("succeeded", "failed", "cannot_tell")}
    assert lines["succeeded"].startswith("Past run (succeeded, as judged by a model):")
    assert lines["failed"].startswith("Past run (failed, as judged by a model):")
    assert lines["cannot_tell"].startswith("Past run (outcome not recorded; a model could not tell):")
