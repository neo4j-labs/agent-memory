"""Apply validation runs before the first mutation, even for a syntactically valid file."""

import copy
from datetime import timedelta
from hashlib import sha256

import pytest

from neo4j_agent_memory import LocalStoreError
from neo4j_agent_memory._slice_format import encoded, read
from support.hostile_slices import payload, tamper
from support.recording import dump
from support.sync_cases import cache
from support.sync_cases import NOW, seed, server, session


HOSTILE_CASES = [
    ("format", "version", "incomplete"),
    ("origin", "agent"),
    ("schema", "model", "dimensions"),
    ("unknown-label", "missing-key", "wrong-key"),
    ("unknown-prop", "sync-state", "merged-member", "empty-merge", "proposal",
     "previous-binding", "served-user", "review-link"),
    ("user-space", "wrong-user", "agent-space", "wrong-agent", "binding", "team-space", "wrong-team", "space-header"),
    ("embedding",),
    ("dangling", "unknown-relation"),
    ("count", "budget", "byte-budget"),
    ("identifier", "revision", "actor", "space-on-tombstone", "wrong-erasure", "wrong-reason", "wrong-withdrawal"),
    ("retired", "rev-retired", "withdrawn", "pre-erasure"),
    ("old", "expired"),
]


@pytest.mark.parametrize("cases", HOSTILE_CASES, ids=[f"check{i}" for i in range(1, len(HOSTILE_CASES) + 1)])
async def test_hostile_slices_leave_cache_untouched(store, cache, config, tmp_path, cases):
    now = NOW
    memory = await server(store, config, clock=lambda: now)
    await seed(memory)
    path = tmp_path / "slice"
    await session(memory).slices.export(path=path, users=["sam"])
    await cache.slices.apply(path)
    before = await dump(cache.store)
    now += timedelta(minutes=2)
    await session(memory).slices.export(path=path, users=["sam"])
    original = read(path)
    for case in cases:
        h, rows = copy.deepcopy(original)
        tamper(case, h, rows)
        path.write_bytes(payload(h, rows))
        with pytest.raises(LocalStoreError):
            await cache.slices.apply(path)
        assert path.exists() and await dump(cache.store) == before, case


async def test_workspace_statement_accepts_an_absent_mark_and_validates_its_type(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope

    source = await server(store, config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    fact = await source.long_term.add_fact(Scope(""), "Shop", "opens", "daily")
    path = tmp_path / "slice"
    await session(source).slices.export(path=path)
    header, [node] = read(path)
    props = node["props"]
    assert props["curated"] is True
    props["curated"] = "false"
    header["budgetedBytes"] = len(encoded(node))
    path.write_bytes(payload(header, [node]))
    with pytest.raises(LocalStoreError):
        await cache.slices.apply(path)

    del props["curated"]
    header["budgetedBytes"] = len(encoded(node))
    path.write_bytes(payload(header, [node]))
    await cache.slices.apply(path)
    assert await cache.store.read("MATCH (s:Statement) RETURN s.id AS id, s.curated AS curated", {}) == [
        {"id": fact.id, "curated": None}]


async def test_checksum_covers_every_record_before_mutation(store, cache, config, tmp_path):
    from neo4j_agent_memory.slices import read_info

    source = await server(store, config)
    await seed(source)
    path = tmp_path / "slice"
    await session(source).slices.export(path=path, users=["sam"])
    data = path.read_bytes()
    header, *body, footer = data.splitlines(keepends=True)
    digest = sha256(b"".join(body)).hexdigest()
    assert footer == encoded({"t": "checksum", "sha256": digest})
    before = await dump(cache.store)
    changed = data.replace(b"message run-a", b"message run-z")
    assert changed != data
    for payload in (
        changed, data[:-len(footer)], data + footer, header + b" " + b"".join(body) + footer,
        data.replace(digest.encode(), b"0" * 64), data + encoded({"t": "withdrawn", "id": "fake"}),
    ):
        path.write_bytes(payload)
        with pytest.raises(LocalStoreError, match="checksum"):
            read_info(path)
        with pytest.raises(LocalStoreError, match="checksum"):
            await cache.slices.apply(path)
        assert path.read_bytes() == payload
        assert await dump(cache.store) == before
