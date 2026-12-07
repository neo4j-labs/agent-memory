"""`memory.retention`, the public audit and undo of retention (ADR 0114, accepted by the owner on
2026-11-28; docs/candidates/22-time-based-forgetting.md A9), on both backends. The listing and the
three writes themselves are tested in `tests/test_retention.py::test_reinstate_release_clear_list`
through these calls; this file adds what the namespace itself promises."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from neo4j_agent_memory import ReadOnlyError, Scope
from test_retention import AGE, LAST, days, memory_of, message, states


async def archived_store(store):
    memory = memory_of(store, AGE)
    await memory.setup()
    ids = {
        "u1-a": await message(memory, "u1", "old in a", days(400), conversation="a"),
        "u1-b": await message(memory, "u1", "old in b", days(400), conversation="b"),
        "u2": await message(memory, "u2", "old too", days(400)),
    }
    await message(memory, "u1", "latest", LAST, conversation="a")
    await message(memory, "u2", "latest", LAST)
    await memory.flush()
    return memory, ids


def test_the_namespace_and_retained_are_public():
    import neo4j_agent_memory
    from neo4j_agent_memory import Retained
    from neo4j_agent_memory.memory import RetentionMemory
    from neo4j_agent_memory.models import Retained as Defined
    from neo4j_agent_memory.retention import Retained as Internal

    assert Retained is Internal is Defined and "Retained" in neo4j_agent_memory.__all__
    for name in ("archived", "reinstate", "release", "clear"):
        assert callable(getattr(RetentionMemory, name)), name
    assert not hasattr(RetentionMemory, "forget")  # retention deletes nothing


async def test_archived_is_scoped_to_the_user_and_the_conversation(store):
    memory, ids = await archived_store(store)
    whole = await memory.retention.archived(Scope("u1"))
    assert sorted(r.id for r in whole) == sorted([ids["u1-a"], ids["u1-b"]])
    only_a = await memory.retention.archived(Scope("u1", conversation_id="a"))
    assert [(r.id, r.conversation_id) for r in only_a] == [(ids["u1-a"], "a")]
    assert [r.id for r in await memory.retention.archived(Scope("u2"))] == [ids["u2"]]
    assert await memory.retention.archived(Scope("u1"), kinds=["statement"]) == []
    assert await memory.retention.archived(Scope("u1"), states=["kept"]) == []
    assert len(await memory.retention.archived(Scope("u1"), limit=1)) == 1


async def test_reinstate_touches_only_the_scope_users_items(store):
    memory, ids = await archived_store(store)
    assert await memory.retention.reinstate(Scope("u2"), [ids["u1-a"], ids["u1-b"]]) == 0
    assert (await states(store))[ids["u1-a"]] == ("archived", "age")
    assert await memory.retention.reinstate(Scope("u1"), [ids["u1-a"], ids["u1-a"], "nothing"]) == 1
    assert [r.id for r in await memory.retention.archived(Scope("u1"), states=["kept"])] == [ids["u1-a"]]
    assert (await states(store, "u2"))[ids["u2"]] == ("archived", "age")
    assert await memory.retention.clear(Scope("u2")) == 1
    assert (await states(store))[ids["u1-a"]] == ("kept", "kept:caller")  # clear keeps a caller's mark
    assert await memory.retention.release(Scope("u1"), [ids["u1-a"]]) == 1
    assert await memory.retention.release(Scope("u1"), [ids["u1-a"]]) == 0  # no longer kept


async def test_the_shared_scope_and_bad_arguments_are_refused(store):
    memory, ids = await archived_store(store)
    for call in (memory.retention.archived(Scope("")), memory.retention.reinstate(Scope(""), [ids["u2"]]),
                 memory.retention.release(Scope(""), [ids["u2"]]), memory.retention.clear(Scope(""))):
        with pytest.raises(ValueError, match="shared scope"):
            await call
    for kwargs in ({"states": ["forgotten"]}, {"kinds": ["entity"]}, {"states": []}, {"limit": 0}, {"limit": True}):
        with pytest.raises(ValueError):
            await memory.retention.archived(Scope("u1"), **kwargs)
    with pytest.raises(TypeError):
        await memory.retention.reinstate(Scope("u1"), ids["u1-a"])  # one string, not a list of ids
    assert (await states(store))[ids["u1-a"]] == ("archived", "age")


async def test_a_read_only_memory_lists_and_refuses_the_writes(store):
    memory, ids = await archived_store(store)
    reader = memory_of(store, AGE, read_only=True)
    assert [r.id for r in await reader.retention.archived(Scope("u2"))] == [ids["u2"]]
    for call in (reader.retention.reinstate(Scope("u1"), [ids["u1-a"]]), reader.retention.release(Scope("u1"), [ids["u1-a"]]),
                 reader.retention.clear(Scope("u1"))):
        with pytest.raises(ReadOnlyError):
            await call


async def test_the_audit_works_with_retention_switched_off(store):
    _, ids = await archived_store(store)
    off = memory_of(store)
    assert not off.config.retention.enabled
    assert [r.id for r in await off.retention.archived(Scope("u2"))] == [ids["u2"]]
    assert await off.retention.clear(Scope("u2")) == 1


LAZY = r"""
import json, sys
import neo4j_agent_memory
from neo4j_agent_memory import Memory, MemoryConfig
from neo4j_agent_memory.stores.base import GraphStore
before = "neo4j_agent_memory.retention" in sys.modules
names = set(dir(neo4j_agent_memory))
from neo4j_agent_memory import Retained
after = "neo4j_agent_memory.retention" in sys.modules
heavy = sorted(m for m in sys.modules if m.split(".")[0] in ("neo4j", "neo4j_graphrag", "graphdatascience"))
print(json.dumps({"before": before, "after": after, "write": "neo4j_agent_memory.write.retention" in sys.modules,
                  "heavy": heavy}))
"""


def test_nothing_of_retention_is_imported_until_it_is_asked_for():
    result = subprocess.run([sys.executable, "-I", "-c", LAZY], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout.strip().splitlines()[-1])
    # `Retained` is a dataclass in `models` since the review of 2026-11-28, so asking for it loads
    # nothing of retention either (it used to load `retention` through a module `__getattr__`).
    assert found == {"before": False, "after": False, "write": False, "heavy": []}, found
