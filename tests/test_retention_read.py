"""Queue rows 22 and 23, the read side (docs/candidates/22-time-based-forgetting.md A6, A7): what
`context()` and `search()` do with retention states, and row 22's recency term. States are set
directly here; the step that sets them is tests/test_retention.py's. No model is called."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest

from graph_seed import CONFIG, RecordingStore
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.models import Hit
from neo4j_agent_memory import retention as R
from test_retention import LAST, NOW, days, message, observation, statement, supersede

READ = {"context.assemble": True}
U = Scope("u1")


def mem(store, values=None, **kw) -> Memory:
    return Memory(store, config=CONFIG.with_values({**READ, **(values or {})}), clock=lambda: NOW, **kw)


async def set_state(store, ids, state="archived") -> None:
    await store.write("UNWIND $ids AS i MATCH (n) WHERE n.id = i AND (n:Message OR n:Statement OR n:Observation) "
                      "SET n.retention = $s", {"ids": list(ids), "s": state})


def sources(context) -> set[str]:
    return {i for section in context.sections for line in section.lines for i in line.sources}


def legs(context, leg):
    return [r for r in context.legs if r.leg == leg]


async def test_ignore_sends_todays_statements(store):
    recording = RecordingStore(store)
    memory = mem(recording)
    await memory.setup()
    for n in range(3):
        await message(memory, "u1", f"the heron flew {n}", days(10 - n))
    await set_state(store, [(await store.read("MATCH (m:Message) RETURN m.id AS id LIMIT 1", {}))[0]["id"]])
    recording.reset()
    before = await memory.context("heron", U)
    calls = list(recording.calls)
    recording.reset()
    other = Memory(recording, config=CONFIG.with_values({**READ, "retention.enabled": True, "retention.by_age": True,
                                                         "search.archived_overfetch": 5}), clock=lambda: NOW)
    after = await other.context("heron", U)
    assert recording.calls == calls and after.text == before.text
    assert not legs(after, "retention") and not legs(after, "recency")


async def test_apply_leaves_archived_out(store):
    values = {"context.retention": "apply", "context.statements": True, "context.instructions": True,
              "context.outline": True, "context.outline_when": "always", "context.outline_kinds": ["observation"]}
    memory = mem(store, values)
    await memory.setup()
    gone = await message(memory, "u1", "the otter swam far", days(20))
    kept = await message(memory, "u1", "the otter slept", days(10))
    s_gone = await statement(memory, "u1", "The otter swims", days(20), source=gone)
    s_kept = await statement(memory, "u1", "The otter sleeps", days(10), source=kept)
    p_gone = await statement(memory, "u1", "Likes otters", days(20), source=gone, label="Preference", kind="preference")
    p_new = await statement(memory, "u1", "Likes seals", days(5), source=kept, label="Preference", kind="preference")
    await supersede(memory, p_gone, p_new)
    await observation(memory, "u1", "o-gone", days(20), content="the otter swam")
    await observation(memory, "u1", "o-kept", days(10), content="the otter slept")
    await set_state(store, [gone, s_gone, p_gone, "o-gone"])
    context = await memory.context("otter", U)
    shown = sources(context)
    assert kept in shown and s_kept in shown and p_new in shown and "o-kept" in shown
    assert not {gone, s_gone, p_gone, "o-gone"} & shown
    report = {r.kind: r for r in legs(context, "retention")}
    assert report["message"].hits >= 1 and report["statement"].hits >= 1
    plain = await mem(store, {**values, "context.retention": "ignore"}).context("otter", U)
    assert {gone, s_gone, "o-gone"} <= sources(plain)


async def test_overfetch_keeps_the_leg_depth(store):
    memory = mem(store, {"context.retention": "apply", "context.leg_depth": 2, "context.max_items": None,
                         "context.retention_overfetch": 2})
    await memory.setup()
    ids = [await message(memory, "u1", f"the lynx {'lynx ' * (5 - n)}ran {n}", days(10 - n)) for n in range(4)]
    plain = await mem(store, {"context.leg_depth": 2, "context.max_items": None}).context("lynx", U)
    top = [i for section in plain.sections for line in section.lines for i in line.sources]
    assert len(top) == 2
    await set_state(store, top)
    context = await memory.context("lynx", U)
    assert len(sources(context)) == 2 and not set(top) & sources(context)
    shorter = await mem(store, {"context.retention": "apply", "context.leg_depth": 2, "context.max_items": None,
                                "context.retention_overfetch": 1}).context("lynx", U)
    assert sources(shorter) == set() and "short" in (legs(shorter, "retention")[0].reason or "")
    assert ids


async def test_include_marks_archived(store):
    memory = mem(store, {"context.retention": "include", "context.statements": True})
    await memory.setup()
    old = await message(memory, "u1", "the badger dug", days(20))
    s_old = await statement(memory, "u1", "The badger digs", days(20), source=old)
    await set_state(store, [old, s_old])
    context = await memory.context("badger", U)
    lines = {line.sources[0]: line.text for section in context.sections for line in section.lines}
    assert lines[old].endswith(R.MARK) and lines[s_old].endswith(R.MARK)
    assert {r.kind: r.hits for r in legs(context, "retention")} == {"message": 1, "statement": 1}


class _Store:
    def __init__(self, rows):
        self.rows = rows

    async def read(self, cypher, params):
        return [row for row in self.rows if row["id"] in params["ids"]]


def _view(rows, **values):
    config = CONFIG.with_values({**READ, **values})
    memory = SimpleNamespace(store=_Store(rows), config=config, _now=lambda: NOW)
    return R.View(memory, U)


def _hits(n):
    return [Hit("message", f"h{i}", None, {}) for i in range(1, n + 1)]


@pytest.mark.parametrize("factor, place", [(0.9, 6), (0.5, 60), (1.0, 0)])  # behind rank 7, rank 61
async def test_demote_factor_orders(factor, place):
    rows = [{"id": "h1", "state": "demoted", "at": None}]
    view = _view(rows, **{"context.retention": "apply", "context.retention_demote_factor": factor})
    ranked = [h.id for h in await view.rank("message", _hits(70))]
    assert ranked.index("h1") == place


async def test_recency_orders_and_half_life_matters():
    rows = [{"id": "h1", "state": None, "at": LAST - timedelta(days=300)},
            {"id": "h2", "state": None, "at": LAST - timedelta(days=10)}]

    async def order(half):
        view = _view(rows, **{"context.recency": True, "context.recency_half_life_days": half,
                              "context.recency_reference": "clock"})
        view._ref = LAST
        return [h.id for h in await view.rank("message", _hits(2))]

    assert await order(30.0) == ["h2", "h1"]  # the later one overtakes at a month's half-life
    assert await order(1.0) == ["h1", "h2"]  # at a day's half-life ten days leave almost nothing: rank decides


async def test_recency_reports_and_reads_the_reference(store):
    memory = mem(store, {"context.recency": True})
    await memory.setup()
    await message(memory, "u1", "the crane stood", days(30))
    await message(memory, "u1", "the crane flew", LAST)
    context = await memory.context("crane", U)
    report = legs(context, "recency")
    assert report and report[0].status == "ran" and report[0].hits == 2


async def test_search_exclude_archived(store):
    memory = Memory(store, config=CONFIG.with_values({"search.exclude_archived": True}), clock=lambda: NOW)
    await memory.setup()
    ids = [await message(memory, "u1", f"the moose walked {n}", days(10 - n)) for n in range(4)]
    fact = await statement(memory, "u1", "The moose walks", days(5), source=ids[0])
    await set_state(store, [ids[0], ids[1], fact])
    result = await memory.search("moose", U, kinds=["message", "fact"], k=2)
    found = {h.id for h in result.hits}
    assert len([h for h in result.hits if h.kind == "message"]) == 2
    assert not {ids[0], ids[1], fact} & found
    plain = await Memory(store, config=CONFIG, clock=lambda: NOW).search("moose", U, kinds=["message", "fact"], k=4)
    assert {ids[0], fact} <= {h.id for h in plain.hits}


async def test_apply_with_nothing_archived_is_todays_context(store):
    """R9 as built: the legs are asked again, deeper, only when one lost an archived row."""
    memory = mem(store, {"context.retention": "apply", "context.leg_depth": 2, "context.max_items": None})
    await memory.setup()
    for n in range(5):
        await message(memory, "u1", f"the ibis {'ibis ' * n}waded", days(10 - n))
    plain = await mem(store, {"context.leg_depth": 2, "context.max_items": None}).context("ibis", U)
    context = await memory.context("ibis", U)
    assert context.text == plain.text
    assert [r.hits for r in legs(context, "retention")] == [0]
