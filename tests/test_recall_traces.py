"""`Memory.recall_traces()`, on both backends: the user's past runs most similar to a task, keyword
and vector legs, and what the render shows."""

from __future__ import annotations

import pytest

from neo4j_agent_memory import Context, Memory, Scope
from test_context_traces import BASE, ON, QUERY, Embedder, lines, make, trace
from support.recording import RecordingStore


def section_lines(found: Context):
    section = found.section("traces")
    return [] if section is None else list(section.lines)


async def test_nothing_stored_gives_an_empty_context_and_writes_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, Embedder(), BASE)
    await memory.setup()
    recording.calls.clear()
    found = await memory.recall_traces(QUERY, Scope("u1"))
    assert found.sections == () and found.text == "" and found.tokens == 0 and found.token_budget is None
    assert {(l.kind, l.leg, l.status) for l in found.legs} == {("trace", "vector", "ran"), ("trace", "fulltext", "ran")}
    assert [call[0] for call in recording.calls] == ["read", "read", "read"]  # the job lookup and two legs; no step read


async def test_one_embedding_and_four_reads_and_no_write(store):
    memory = await make(store)
    await trace(memory, "u1", "c1", "booking", ["a"])
    recording = RecordingStore(store)
    calls = []

    class Counting(Embedder):
        def embed_query(self, text):
            calls.append(text)
            return super().embed_query(text)

    reader = Memory(recording, Counting(), BASE, read_only=True)
    found = await reader.recall_traces(QUERY, Scope("u1"))
    assert len(section_lines(found)) == 1
    assert calls == [QUERY]
    assert [call[0] for call in recording.calls] == ["read", "read", "read", "read"]


async def test_successful_first_then_not_recorded_then_a_warning_outside_k(store):
    memory = await make(store, BASE)  # context.traces off: the verb does not read it
    unknown = await trace(memory, "u1", "c1", "booking", ["a"], success=None)
    good = await trace(memory, "u1", "c2", "booking!!!!", ["b"], success=True)
    bad = await trace(memory, "u1", "c3", "booking!", ["c"], success=False, outcome="It failed.")
    other = await trace(memory, "u1", "c4", "booking!!", ["d"], success=False)
    found = await memory.recall_traces(QUERY, Scope("u1"))
    got = section_lines(found)
    assert [l.sources[0] for l in got[:2]] == [good, unknown]
    assert got[2].sources[0] in {bad, other}  # the two failed runs' fulltext ranks decide the warning
    assert got[0].text.startswith("Past run (succeeded): ") and got[1].text.startswith("Past run (outcome not recorded): ")
    assert got[2].text.startswith("Warning, a similar past run failed: ")
    assert all(l.kind == "trace" for l in got) and found.sections[0].name == "traces"
    assert found.text == found.sections[0].text and found.tokens > 0 and found.token_budget is None
    # k counts the trace lines, not the warning
    one = await memory.recall_traces(QUERY, Scope("u1"), k=1)
    one_lines = section_lines(one)
    assert one_lines[0].sources[0] == good and one_lines[1].sources[0] in {bad, other}
    omitted = await make(store, BASE.with_values({"context.traces_failed": "omit"}))
    assert [l.sources[0] for l in section_lines(await omitted.recall_traces(QUERY, Scope("u1")))] == [good, unknown]
    two = await make(store, BASE.with_values({"context.traces_warnings": 2}))
    assert len(section_lines(await two.recall_traces(QUERY, Scope("u1")))) == 4


async def test_k_bounds_the_trace_lines_and_traces_max_does_not(store):
    memory = await make(store, BASE.with_values({"context.traces_max": 1}))
    ids = [await trace(memory, "u1", f"c{i}", "booking" + "!" * i, [f"tool{i}"]) for i in range(5)]
    found = section_lines(await memory.recall_traces(QUERY, Scope("u1"), k=4))
    assert len(found) == 4 and {line.sources[0] for line in found} <= set(ids)
    assert len(section_lines(await memory.recall_traces(QUERY, Scope("u1")))) == 3  # the default k
    assert len(section_lines(await memory.recall_traces(QUERY, Scope("u1"), k=50))) == 5


async def test_char_budget_bounds_each_line_and_defaults_to_traces_chars(store):
    memory = await make(store, BASE.with_values({"context.traces_chars": 150}))
    await trace(memory, "u1", "c1", "booking " + "with many words " * 20, ["a", "b", "c"], outcome="Done. " * 60)
    [default] = section_lines(await memory.recall_traces(QUERY, Scope("u1")))
    assert len(default.text) <= 150 and not default.whole
    [cut] = section_lines(await memory.recall_traces(QUERY, Scope("u1"), char_budget=90))
    assert len(cut.text) <= 90 and not cut.whole
    [roomy] = section_lines(await memory.recall_traces(QUERY, Scope("u1"), char_budget=5000))
    # The line fits, but the task and outcome still exceed their individual limits.
    assert not roomy.whole and len(roomy.text) > 150 and roomy.text.count("…") == 2


async def test_the_lines_are_the_context_sections_lines(store):
    memory = await make(store)
    for i, tools in enumerate((["a", "b"], ["a", "b"], ["c"], ["d"])):
        await trace(memory, "u1", f"c{i}", "booking" + "!" * i, tools, success=(None if i == 3 else True))
    recalled = section_lines(await memory.recall_traces(QUERY, Scope("u1")))
    assert recalled == lines(await memory.context(QUERY, Scope("u1")))
    assert len(recalled) == 3  # the second a,b chain is left out by traces_dedupe


async def test_sources_are_the_trace_then_the_shown_steps(store):
    memory = await make(store)
    shown = await trace(memory, "u1", "c1", "booking", ["find_booking", "move_booking"])
    [line] = section_lines(await memory.recall_traces(QUERY, Scope("u1")))
    full = await memory.reasoning.get_trace_with_steps(Scope("u1", conversation_id="c1"), shown)
    assert line.sources == (shown, *(s.id for s in full.steps))


async def test_scope_isolation(store):
    memory = await make(store)
    mine = await trace(memory, "u1", "c1", "booking", ["a"])
    theirs = await trace(memory, "u2", "c2", "booking!", ["b"])
    shared = await trace(memory, "", "c3", "booking!!", ["c"])
    await trace(memory, "u1", "c4", "booking!!!", ["e"], complete=False)  # running: never shown
    assert [l.sources[0] for l in section_lines(await memory.recall_traces(QUERY, Scope("u1", conversation_id="x")))] == [mine]
    assert [l.sources[0] for l in section_lines(await memory.recall_traces(QUERY, Scope("u2")))] == [theirs]
    assert [l.sources[0] for l in section_lines(await memory.recall_traces(QUERY, Scope("")))] == [shared]
    assert section_lines(await memory.recall_traces(QUERY, Scope("u3"))) == []


async def test_no_embedder_finds_a_trace_by_keywords(store):
    """recall_traces()'s fulltext leg runs with or without an embedder."""
    memory = await make(store)
    shown = await trace(memory, "u1", "c1", "booking", ["a"])
    found = await Memory(store, None, ON).recall_traces(QUERY, Scope("u1"))
    assert [line.sources[0] for line in section_lines(found)] == [shown]
    assert {(l.leg, l.status, l.reason) for l in found.legs} == {
        ("vector", "skipped", "no embedder is configured"), ("fulltext", "ran", None)}
    off = await Memory(store, Embedder(), ON.with_values({"search.vector": False})).recall_traces(QUERY, Scope("u1"))
    assert [line.sources[0] for line in section_lines(off)] == [shown]
    assert {(l.leg, l.status) for l in off.legs} == {("vector", "off"), ("fulltext", "ran")}


@pytest.mark.parametrize("args, error", [
    ((3,), TypeError),
    (("t", Scope("u1"), 0), ValueError),
    (("t", Scope("u1"), True), ValueError),
    (("t", Scope("u1"), 3, 0), ValueError),
    (("t", Scope("u1"), 3, 2.5), ValueError),
])
async def test_arguments_are_checked(store, args, error):
    memory = Memory(store, Embedder(), BASE)
    if len(args) == 1:
        args = (args[0], Scope("u1"))
    with pytest.raises(error):
        await memory.recall_traces(*args)
