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
    total, all_steps = steps_that_mattered(steps, 10)
    assert total == 5 and [s["id"] for _, s in all_steps] == ["s1", "s2", "s3", "s4", "s6"]
    # Last per tool and the last step, with their original numbers.
    assert steps_that_mattered(steps, 4) == (5, [(2, steps[1]), (3, steps[2]), (5, steps[5])])
    assert steps_that_mattered(steps, 2) == (5, [(3, steps[2]), (5, steps[5])])


# Three steps whose full render is 508 characters. Counting the omission marker
# makes the last two take 414 characters and the last one alone 304.
TASK = "Check why booking requests are failing."
CALLS = [
    ("check the plan", "get_plan", {"account": "booking-platform"}, {"plan": "enterprise", "quota": 9000}),
    ("read the metrics", "get_db_metrics", {"window": "last 60 mins"}, {"connections": 100, "p95_ms": 250}),
    ("search the knowledge base", "search_kb", {"query": "connection limit"},
     {"article": "Check the maximum open connections."}),
]
OUTCOME = "Raised the connection limit."
HEAD = f"Past run (succeeded): {TASK} "
FIRST = '1. check the plan [get_plan({"account":"booking-platform"}) -> success: {"plan":"enterprise","quota":9000}]'
SECOND = '2. read the metrics [get_db_metrics({"window":"last 60 mins"}) -> success: {"connections":100,"p95_ms":250}]'
THIRD = ('3. search the knowledge base [search_kb({"query":"connection limit"}) -> success: '
         '{"article":"Check the maximum open connections."}]')
TAIL = f". Tools used: get_plan, get_db_metrics, search_kb. Outcome: {OUTCOME}"
FULL = f"{HEAD}Steps: {FIRST}; {SECOND}; {THIRD}{TAIL}"
TWO = f"{HEAD}Steps (2 of 3 shown): {SECOND}; {THIRD}{TAIL}"
ONE = f"{HEAD}Steps (1 of 3 shown): {THIRD}{TAIL}"
TRACE_CASES = [
    (None, 6, FULL, 3), (430, 6, TWO, 2), (400, 6, ONE, 1),
    (300, 6, ONE.removesuffix(" limit.") + "…", 1), (None, 2, TWO, 2),
]


async def three_step_trace(memory, scope, *, success=True):
    run = await memory.reasoning.start_trace(scope, TASK)
    ids = []
    for action, tool, args, result in CALLS:
        step = await memory.reasoning.add_step(scope, run.id, action=action)
        await memory.reasoning.record_tool_call(scope, step.id, tool, args, result=result)
        ids.append(step.id)
    await memory.reasoning.complete_trace(scope, run.id, outcome=OUTCOME, success=success)
    return run.id, ids


@pytest.mark.parametrize("limit,count,expected,shown", TRACE_CASES)
async def test_trace_step_numbers_survive_both_limits(store, limit, count, expected, shown):
    scope = Scope("u1", "c1")
    config = ON.with_values({"context.traces_steps": count})
    memory = await make(store, config)
    run_id, ids = await three_step_trace(memory, scope)
    [line] = lines(await memory.recall_traces(TASK, scope, char_budget=limit))
    assert line.text == expected and len(line.text) <= (limit or config.context.traces_chars)
    assert line.sources == (run_id, *ids[-shown:])
    assert line.whole is (shown == 3)
    if limit:
        memory = Memory(store, Embedder(), config.with_values({"context.traces_chars": limit}))
    assert lines(await memory.context(TASK, scope)) == [line]


def test_step_numbers_ignore_empty_steps_and_keep_gaps_for_omissions():
    run = {"task": "Book", "success": True}
    steps = [{"id": "empty", "actionTaken": "  "}, {"id": "a", "toolCalls": [{"toolName": "find"}]},
             {"id": "b", "actionTaken": "check"}, {"id": "c", "actionTaken": "book"}]
    text, ids, whole = render_trace(run, steps, ContextConfig())
    assert "Steps: 1. [find() -> unknown]; 2. check; 3. book." in text
    assert ids == ("a", "b", "c") and whole
    text, ids, whole = render_trace(run, steps, ContextConfig(traces_steps=2))
    assert "Steps (2 of 3 shown): 1. [find() -> unknown]; 3. book." in text
    assert ids == ("a", "c") and not whole


def test_trace_omission_marker_fits_the_character_limit():
    run = {"task": TASK, "outcome": OUTCOME, "success": True}
    steps = [{"id": name, "actionTaken": action,
              "toolCalls": [{"toolName": name, "input": args, "output": result, "status": "success"}]}
             for action, name, args, result in CALLS]
    for limit in range(50, 1001, 50):
        text, _, whole = render_trace(run, steps, ContextConfig(traces_chars=limit))
        assert len(text) <= limit
        assert whole == (limit >= len(FULL))


async def test_judged_reason_gives_way_before_numbered_steps(store):
    from test_write_outcome import model

    scope = Scope("u1", "c1")
    config = ON.with_values({"outcome.enabled": True})
    memory = Memory(store, Embedder(), config, llm=model())
    await memory.setup()
    run, ids = await three_step_trace(memory, scope, success=None)
    assert (await memory.flush()).complete
    [full] = lines(await memory.recall_traces(TASK, scope))
    assert full.whole and full.text.endswith("Judged: Scripted succeeded verdict.")
    [bare] = lines(await memory.recall_traces(TASK, scope, char_budget=540))
    assert bare.text == full.text.split(" Judged:")[0] and not bare.whole
    [cut] = lines(await memory.recall_traces(TASK, scope, char_budget=450))
    assert "Judged:" not in cut.text and f"Steps (2 of 3 shown): {SECOND}; {THIRD}" in cut.text
    assert cut.sources == (run, *ids[1:]) and not cut.whole
    reader = Memory(store, Embedder(), config.with_values({"context.traces_steps": 2}))
    [limited] = lines(await reader.context(TASK, scope))
    assert "Judged:" in limited.text and "Steps (2 of 3 shown): 2." in limited.text and not limited.whole


@pytest.mark.parametrize("field", ["task", "outcome", "judgedReason"])
def test_a_field_cut_makes_a_trace_incomplete_even_with_room_on_the_line(field):
    trace = {"task": TASK, "judgedVerdict": "succeeded", field: "x" * 201}
    text, _, whole = render_trace(trace, [], ContextConfig(), judged=True)
    assert "…" in text and not whole


@pytest.mark.parametrize("step", [
    {"actionTaken": "x" * 141},
    {"toolCalls": [{"input": "x" * 81}]},
    {"toolCalls": [{"output": "x" * 121}]},
    {"toolCalls": [{"error": "x" * 121}]},
])
def test_a_shortened_step_makes_a_trace_incomplete(step):
    text, shown, whole = render_trace({"task": TASK}, [{"id": "s", **step}], ContextConfig())
    assert "Steps: 1." in text and "…" in text and shown == ("s",) and not whole


def test_traces_chars_cuts_a_line():
    trace_row = {"task": "t " * 300, "outcome": "o " * 300, "success": True}
    steps = [{"id": f"s{i}", "actionTaken": "x" * 100, "toolCalls": []} for i in range(5)]
    text, shown, whole = render_trace(trace_row, steps, ContextConfig(traces_chars=300))
    assert len(text) <= 300 and text.endswith("…") and not whole and shown == ("s4",)
    assert "Steps (1 of 5 shown): 5." in text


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


async def test_equally_similar_runs_show_the_newest(store):
    """Runs of the same task tie by vector; the newest is the one shown (it is the most current)."""
    memory = await make(store)
    older = await trace(memory, "u1", "c1", "booking", ["a", "b"], outcome="Old plan.")
    newer = await trace(memory, "u1", "c2", "booking", ["a", "b"], outcome="New plan.")
    for _ in range(3):
        assert [l.sources[0] for l in lines(await memory.context(QUERY, Scope("u1")))] == [newer]
    kept = await make(store, ON.with_values({"context.traces_dedupe": False}))
    assert [l.sources[0] for l in lines(await kept.context(QUERY, Scope("u1")))] == [newer, older]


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
