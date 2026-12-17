"""Shared helpers for the tests of the synchronous facade and the integrations built on it.

`sync_memory` opens a store that no event loop has used yet, so a `SyncMemory` owns it from the
start: on Neo4j the database is wiped with the synchronous driver (an async wipe would bind the
store's pooled connections to the test's loop). The stand-ins for the protocol live in
protocol_doubles.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.sync import SyncMemory
from protocol_doubles import AsyncStandIn, SyncStandIn, UnitEmbedder  # noqa: F401  (re-exported)
from support.neo4j_target import fresh_neo4j_store

CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
BACKENDS = ["neo4j", "relate"]


def fresh_store(kind: Literal["neo4j", "relate"], tmp_path: Path, name: str = "store") -> Neo4jStore | RelateStore:
    """A store no event loop has used: a Neo4jStore over a new driver, or a RelateStore."""
    if kind == "neo4j":
        return fresh_neo4j_store()
    if kind == "relate":
        return RelateStore(tmp_path / f"{name}.rl")
    raise ValueError(f"unsupported test backend: {kind!r}")


def sync_memory(kind: Literal["neo4j", "relate"], tmp_path: Path, *, config: MemoryConfig = CONFIG,
                setup: bool = True, name: str = "store", **options: Any) -> SyncMemory:
    """`name` names the Relate file: a test that already holds the `store` fixture's
    file (`tmp_path / "store.rl"`) must pass another, or the second open is refused."""
    sync = SyncMemory(Memory(fresh_store(kind, tmp_path, name), config=config, **options))
    if setup:
        sync.setup()
    return sync
