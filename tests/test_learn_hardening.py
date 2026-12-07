"""Two `learn` defect fixes (docs/candidates/hardening-2026-11-27.md sections 5.4 and 5.5), on
both backends, with the scripted fake model of `tests/test_learn.py`. Since the owner's decision
of 2026-11-28 (ADR 0108, accepted) the fixes are the defaults; the old values
(`learn.linear_history = False`, `learn.later_runs = "family"`) still give the defects, which
the off cases pin."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import ConfigError, Scope
from test_learn import ALL, BOOKING, ON, count, make, record, skills

import pytest

CYCLE = "MATCH p = (v:SkillVersion)-[:SUPERSEDES*1..10]->(v) RETURN count(p) AS n"


async def versions(memory: Any) -> list[dict[str, Any]]:
    return await memory.store.read("MATCH (sv:SkillVersion) RETURN sv.id AS id, sv.version AS version ORDER BY version", {})


async def settle_a_b_a(store: Any, linear: bool | None) -> Any:
    base = ON if linear is None else ON.with_values({"learn.linear_history": linear})
    memory = await make(store, base.with_values({"learn.max_decisions": 12}))
    for i in range(2):
        await record(memory, "u1", f"c{i}", "Change booking", BOOKING)
    for n in (12, 11, 12):
        settled = await make(store, base.with_values({"learn.max_decisions": n}))
        await settled.learn(Scope("u1"))
    return memory


async def test_settings_a_b_a_close_a_supersedes_cycle_when_linear_history_is_off(store):
    memory = await settle_a_b_a(store, linear=False)
    assert await count(memory, CYCLE) > 0  # the defect, as it stands with the value off
    assert len(await versions(memory)) == 2


async def test_linear_history_gives_the_third_version_a_new_id(store):
    memory = await settle_a_b_a(store, linear=True)
    assert await count(memory, CYCLE) == 0
    found = await versions(memory)
    assert [v["version"] for v in found] == ["1.0.0", "1.1.0", "1.2.0"]
    [skill] = await skills(memory)
    assert skill["versionId"] == found[-1]["id"]
    again = await make(store, ON.with_values({"learn.linear_history": True, "learn.max_decisions": 12}))
    assert "unchanged" in (await again.learn(Scope("u1"))).stage("learn").written  # nothing changed: nothing new
    assert len(await versions(memory)) == 3


async def full_family_then_failures(store: Any, later_runs: str | None) -> Any:
    values: dict[str, Any] = {"learn.max_group_traces": 2, "learn.refresh_after": 9}
    if later_runs is not None:
        values["learn.later_runs"] = later_runs
    cfg = ALL.with_values(values)
    memory = await make(store, cfg)
    for i in range(2):
        await record(memory, "u1", f"c{i}", "Change booking", BOOKING)
    await memory.learn(Scope("u1"))
    for i in range(3):
        await record(memory, "u1", f"f{i}", "Change booking", BOOKING, success=False)
    await memory.learn(Scope("u1"))
    return memory


async def test_with_a_full_family_later_failures_are_not_counted_by_family(store):
    memory = await full_family_then_failures(store, "family")
    [skill] = await skills(memory)
    assert skill["status"] == "published"  # the defect: retirement cannot fire
    rows = await memory.store.read("MATCH (sv:SkillVersion {id: $id}) RETURN sv.laterFailures AS f", {"id": skill["versionId"]})
    assert rows == [{"f": 0}]


async def test_by_leader_later_failures_retire_the_skill_once_its_family_is_full(store):
    memory = await full_family_then_failures(store, "leader")
    [skill] = await skills(memory)
    rows = await memory.store.read("MATCH (sv:SkillVersion {id: $id}) RETURN sv.laterFailures AS f", {"id": skill["versionId"]})
    assert rows == [{"f": 3}]
    assert skill["status"] == "archived" and skill["retiredReason"] == "later_runs_failed"


def test_the_values_are_checked():
    for bad in ({"learn.later_runs": "all"}, {"learn.linear_history": "yes"}):
        with pytest.raises(ConfigError):
            ON.with_values(bad)


# --- The defaults since 2026-11-28 (ADR 0108, accepted) -----------------------------------


def test_the_fixes_are_the_defaults():
    assert ON.learn.linear_history is True and ON.learn.later_runs == "leader"


async def test_by_default_a_b_a_settings_close_no_supersedes_cycle(store):
    memory = await settle_a_b_a(store, linear=None)
    assert await count(memory, CYCLE) == 0
    assert [v["version"] for v in await versions(memory)] == ["1.0.0", "1.1.0", "1.2.0"]


async def test_by_default_later_failures_retire_the_skill_once_its_family_is_full(store):
    memory = await full_family_then_failures(store, None)
    [skill] = await skills(memory)
    assert skill["status"] == "archived" and skill["retiredReason"] == "later_runs_failed"
