"""Small entity graphs for the GDS track's tests (rows 14, 6, 15 and 8): users with
messages that mention entities, statements about them and relations between them,
written through the Memory API where it has a verb and by plain Cypher for the links
the write stages would make (MENTIONS, ABOUT). No model is called."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import combinations
from typing import Any, Mapping, Sequence

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope

T0 = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


class RecordingStore:
    """Passes every call to the store underneath and records it; `fail` makes a matching call raise."""

    def __init__(self, inner: Any, fail: Any = None) -> None:
        self.inner = inner
        self.calls: list[tuple[str, Any]] = []
        self.fail = fail

    @property
    def supports_forget_jobs(self) -> bool:
        return getattr(self.inner, "supports_forget_jobs", False)

    def _check(self, kind: str, payload: Any) -> None:
        if self.fail is not None and self.fail(kind, payload):
            raise RuntimeError("injected failure")

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("read", cypher))
        self._check("read", (cypher, params))
        return await self.inner.read(cypher, params)

    async def _read_bounded(self, cypher: str, params: Mapping[str, Any], timeout: float) -> list[dict[str, Any]]:
        """Forwards the server-side bound of a GDS call (10-salience-and-paths.md A2), recorded as a read."""
        self.calls.append(("read", cypher))
        self._check("read", (cypher, params))
        bounded = getattr(self.inner, "_read_bounded", None)
        return await (bounded(cypher, params, timeout) if callable(bounded) else self.inner.read(cypher, params))

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        self.calls.append(("write", cypher))
        self._check("write", (cypher, params))
        await self.inner.write(cypher, params)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self.calls.append(("write_batch", [cypher for cypher, _ in ops]))
        self._check("write_batch", ops)
        await self.inner.write_batch(ops)

    async def close(self) -> None:
        await self.inner.close()

    def reset(self) -> None:
        self.calls.clear()

    @property
    def writes(self) -> list[Any]:
        return [call for call in self.calls if call[0] != "read"]

    @property
    def gds(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "read" and "gds." in call[1]]


async def entity(memory: Memory, user: str, name: str, kind: str = "person", **props: Any) -> str:
    """An entity of `user`, with `props` set on it (mentionCount, mergedInto, ...)."""
    stored = await memory.long_term.add_entity(Scope(user), name, kind)
    if props:
        await memory.store.write("MATCH (e:Entity {id: $id}) SET e += $props", {"id": stored.id, "props": props})
    return stored.id


async def say(memory: Memory, user: str, text: str, mentions: Sequence[str], *, conversation: str | None = None,
              at: datetime | None = None, message_id: str | None = None) -> str:
    """One message of `user` naming the entities `mentions` (ids), as extraction would link it."""
    scope = Scope(user, conversation_id=conversation or f"c-{user}")
    message = (await memory.remember(scope, [{"role": "user", "content": text, "created_at": at or T0,
                                              **({"id": message_id} if message_id else {})}]))[0]
    if mentions:
        await memory.store.write(
            "UNWIND $ids AS eid MATCH (m:Message {id: $mid}), (e:Entity {id: eid}) MERGE (m)-[:MENTIONS]->(e)",
            {"mid": message.id, "ids": list(mentions)})
    return message.id


async def fact(memory: Memory, user: str, text: str, about: Sequence[str], *, source: str | None = None,
               at: datetime | None = None, conversation: str | None = None) -> str:
    """A Statement:Fact of `user` ABOUT the entities `about`, EXTRACTED_FROM `source` if given."""
    scope = Scope(user, conversation_id=conversation or f"c-{user}")
    stored = await memory.long_term.add_fact(scope, "the user", "said", text)
    await memory.store.write(
        "MATCH (s:Statement {id: $sid}) SET s.text = $text, s.saidAt = $at "
        "WITH s UNWIND $ids AS eid MATCH (e:Entity {id: eid}) MERGE (s)-[:ABOUT]->(e)",
        {"sid": stored.id, "ids": list(about), "text": text, "at": at or T0})
    if source:
        await memory.store.write("MATCH (s:Statement {id: $sid}), (m:Message {id: $mid}) MERGE (s)-[:EXTRACTED_FROM]->(m)",
                                 {"sid": stored.id, "mid": source})
    return stored.id


async def groups(memory: Memory, user: str, named: Sequence[Sequence[str]], *, user_entity: bool = True,
                 conversation: str | None = None) -> dict[str, str]:
    """For each group of names, one entity each and one message per pair naming both (and the
    user's own entity, the hub the communities leave out). Returns name to entity id."""
    ids: dict[str, str] = {}
    hub = await entity(memory, user, "user", "person") if user_entity else None
    for group in named:
        for name in group:
            if name not in ids:
                ids[name] = await entity(memory, user, name)
    step = 0
    for group in named:
        for a, b in combinations(group, 2):
            step += 1
            mentioned = [ids[a], ids[b], *([hub] if hub else [])]
            await say(memory, user, f"{a} met {b} again", mentioned, conversation=conversation,
                      at=T0 + timedelta(minutes=step))
    if hub:
        ids["user"] = hub
    return ids


async def communities_of(store: Any, user: str) -> dict[str, list[str]]:
    """Community id to its members' names, for one user."""
    rows = await store.read(
        "MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community) WHERE c.userId = $u RETURN c.id AS c, e.name AS name ORDER BY c, name",
        {"u": user})
    out: dict[str, list[str]] = {}
    for row in rows:
        out.setdefault(row["c"], []).append(row["name"])
    return out


def partition(found: Mapping[str, list[str]]) -> set[frozenset[str]]:
    return {frozenset(members) for members in found.values()}
