"""A store opened read-only (issue 11, ADR 0226), on Neo4j and on embedded Relate.

Relate opens the file with relate-db's read-only open: no file is created, a write fails at
the engine and a missing file is an error. Neo4j runs every transaction of the store in read
access mode (its reads always were). On both, the store's `write()` and `write_batch()`
raise ReadOnlyError before anything is sent, and a `Memory` over the store is read-only.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI, open_neo4j
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, ReadOnlyError, Scope, StoreError, migrate, setup
from neo4j_agent_memory.stores import Neo4jStore, RelateStore

ALICE = Scope("alice", conversation_id="c1")
UNPINNED = MemoryConfig(embedding=EmbeddingConfig(dimensions=8))
PINNED = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))


async def count(store, label: str = "Probe") -> int:
    return (await store.read(f"MATCH (n:{label}) RETURN count(n) AS n", {}))[0]["n"]


class _Relate:
    """Each writable store is a new file; reopening one read-only closes its writer first, since
    relate-db refuses a read-only open beside a writable one."""

    def __init__(self, tmp_path: Path) -> None:
        self.folder, self.files = tmp_path, 0

    async def writable(self) -> RelateStore:
        self.files += 1
        return await RelateStore.open(self.folder / f"store{self.files}.rl")

    async def read_only(self, writer: RelateStore) -> RelateStore:
        await writer.close()
        return await RelateStore.open(writer.path, read_only=True)


class _Neo4j:
    """The test database: each writable store starts from it wiped; a read-only store is a second
    connection to it."""

    async def writable(self) -> Neo4jStore:
        return await open_neo4j()

    async def read_only(self, writer: Neo4jStore) -> Neo4jStore:
        await writer.close()
        return Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE, read_only=True)


@pytest.fixture(params=["neo4j", "relate"])
def engine(request, tmp_path):
    return _Neo4j() if request.param == "neo4j" else _Relate(tmp_path)


@pytest.fixture
async def read_only_store(engine):
    """A store set up and holding one message, opened read-only."""
    writer = await engine.writable()
    memory = Memory(writer, config=UNPINNED)
    await memory.setup()
    await memory.remember(ALICE, [{"role": "user", "content": "my budget is 6200"}])
    store = await engine.read_only(writer)
    try:
        yield store
    finally:
        await store.close()


async def test_a_read_only_store_reads_and_refuses_every_write(read_only_store):
    store = read_only_store
    assert store.read_only is True
    assert await count(store, "Message") == 1
    with pytest.raises(ReadOnlyError):
        await store.write("CREATE (:Probe {x: 1})", {})
    with pytest.raises(ReadOnlyError):
        await store.write_batch([("CREATE (:Probe {x: 1})", {})])
    # A write sent through read() reaches the engine, which refuses it with its own error.
    with pytest.raises(Exception, match="(?i)read access mode|read-only mode") as raised:
        await store.read("CREATE (:Probe {x: 2}) RETURN 1 AS x", {})
    assert not isinstance(raised.value, (ReadOnlyError, StoreError))
    with pytest.raises(Exception, match="(?i)read access mode|read-only mode"):
        await store.read("CREATE INDEX probe_x IF NOT EXISTS FOR (p:Probe) ON (p.x)", {})
    assert await count(store) == 0


async def test_a_memory_over_a_read_only_store_is_read_only(read_only_store):
    store = read_only_store
    memory = Memory(store, config=PINNED)  # read_only not passed
    assert memory.read_only is True
    status = await memory.setup()  # checks; does not try to record the configured model
    assert (status.action, status.embedding_model) == ("verified", None)
    with pytest.raises(ReadOnlyError):
        await memory.remember(ALICE, [{"role": "user", "content": "more"}])
    assert len((await memory.short_term.get_conversation(ALICE)).messages) == 1
    # The schema functions honour the store too: setup() writes nothing, migrate() refuses to write.
    assert (await setup(store, PINNED)).embedding_model is None
    with pytest.raises(ReadOnlyError):
        await migrate(store, PINNED)  # would record the model on a store recorded without one


async def test_a_writable_store_reports_it(store):
    assert store.read_only is False


# --- Relate: relate-db's read-only open ---------------------------------------------


async def test_relate_read_only_open_of_a_missing_file_is_an_error_and_creates_nothing(tmp_path):
    missing = tmp_path / "missing.rl"
    with pytest.raises(Exception, match="not found") as raised:
        await RelateStore.open(missing, read_only=True)
    assert not isinstance(raised.value, StoreError)
    with pytest.raises(Exception, match="not found"):
        RelateStore(missing, read_only=True)
    assert not missing.exists() and os.listdir(tmp_path) == []


async def test_relate_read_only_open_leaves_the_file_as_it_was(tmp_path):
    path = tmp_path / "store.rl"
    writer = Memory(await RelateStore.open(path), config=UNPINNED)
    await writer.setup()
    await writer.remember(ALICE, [{"role": "user", "content": "hello"}])
    await writer.close()
    before = Path(path).read_bytes(), os.stat(path).st_mtime_ns
    reader = Memory(RelateStore(path, read_only=True), config=PINNED)
    try:
        await reader.setup()
        await reader.search("hello", Scope("alice"))
        with pytest.raises(Exception, match="(?i)read-only mode"):
            await reader.store.read("MATCH (m:Message) SET m.content = 'changed' RETURN 1 AS x", {})
    finally:
        await reader.close()
    assert (Path(path).read_bytes(), os.stat(path).st_mtime_ns) == before
    assert sorted(os.listdir(tmp_path)) == ["store.rl"]


async def test_relate_readers_share_a_file_and_exclude_a_writer(tmp_path):
    """As relate-db 1.2.0 behaves: read-only opens of one file can be held together, but not
    beside a writable open, in this process or another (a writable open holds the file's lock)."""
    path = tmp_path / "store.rl"
    await (await RelateStore.open(path)).close()
    first = await RelateStore.open(path, read_only=True)
    second = await RelateStore.open(path, read_only=True)
    try:
        with pytest.raises(Exception, match="storage locked"):
            await RelateStore.open(path)
    finally:
        await first.close()
        await second.close()
    writer = await RelateStore.open(path)
    try:
        with pytest.raises(Exception, match="storage locked"):
            await RelateStore.open(path, read_only=True)
    finally:
        await writer.close()


# --- Neo4j: read access mode ------------------------------------------------------------


async def test_neo4j_read_only_sessions_run_in_read_access_mode(neo4j_store):
    from neo4j import READ_ACCESS

    store = Neo4jStore(neo4j_store._driver, NEO4J_DATABASE, read_only=True)
    seen: list[dict] = []
    open_session = store._driver.session

    def recording(**kwargs):
        seen.append(kwargs)
        return open_session(**kwargs)

    store._driver.session = recording
    try:
        await store.read("RETURN 1 AS x", {})
        with pytest.raises(ReadOnlyError):
            await store._write_bounded("CREATE (:Probe)", {}, 5.0)
    finally:
        del store._driver.session
    assert [kwargs.get("default_access_mode") for kwargs in seen] == [READ_ACCESS]


async def test_restore_graph_into_a_read_only_store_is_refused_before_anything_is_written(engine, tmp_path):
    """Review of the W0 fixes: a restore into a store opened read-only raises the store's
    ReadOnlyError before it writes, not a SnapshotError telling the caller to wipe a store it
    never touched."""
    from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph

    source = await engine.writable()
    memory = Memory(source, config=UNPINNED)
    await memory.setup()
    await memory.remember(ALICE, [{"role": "user", "content": "my budget is 6200"},
                                  {"role": "assistant", "content": "noted"}])
    await memory.long_term.add_fact(ALICE, "Alice", "HAS_BUDGET", "6200")
    info = await snapshot_graph(source, tmp_path / "snap.jsonl")
    assert info.nodes > 3
    await source.close()
    empty = await engine.writable()
    await Memory(empty, config=UNPINNED).setup()
    target = await engine.read_only(empty)
    try:
        assert (await count(target, "Message"), await count(target, "Statement")) == (0, 0)
        with pytest.raises(ReadOnlyError, match="read-only"):
            await restore_graph(target, tmp_path / "snap.jsonl")
        assert (await count(target, "Message"), await count(target, "Statement")) == (0, 0)
    finally:
        await target.close()


async def test_read_only_is_an_optional_store_member_with_a_writable_default(tmp_path):
    """ADR 0253: a store that does not declare read_only is still a store, and writable; one that
    declares it True makes its Memory read-only."""
    from neo4j_agent_memory.stores import GraphStore
    from neo4j_agent_memory.stores.base import is_read_only

    class Plain:  # the four coroutines and nothing more
        def __init__(self, inner):
            self.inner = inner

        async def read(self, cypher, params):
            return await self.inner.read(cypher, params)

        async def write(self, cypher, params):
            await self.inner.write(cypher, params)

        async def write_batch(self, ops):
            await self.inner.write_batch(ops)

        async def close(self):
            await self.inner.close()

    class Declaring(Plain):
        read_only = True

    inner = await RelateStore.open(tmp_path / "store.rl")
    try:
        assert isinstance(Plain(inner), GraphStore) and not is_read_only(Plain(inner))
        memory = Memory(Plain(inner), config=UNPINNED)
        assert memory.read_only is False
        await memory.setup()
        await memory.remember(ALICE, [{"role": "user", "content": "hello"}])
        assert is_read_only(Declaring(inner)) and Memory(Declaring(inner), config=UNPINNED).read_only is True

        class Wrong(Plain):
            read_only = "yes"

        with pytest.raises(StoreError, match=r"^Wrong\.read_only must be a bool, got 'yes'$"):
            Memory(Wrong(inner), config=UNPINNED)
    finally:
        await inner.close()
