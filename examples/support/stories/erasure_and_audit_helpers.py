"""Plumbing only `04-erasure-and-audit.ipynb` uses: reading the graph for inventories and
evidence, comparing them, auditing stored properties and simulating an interruption. The
notebook makes the memory and erasure calls it teaches in its own cells."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Awaitable, Mapping, Sequence
from unittest.mock import patch

from neo4j_agent_memory import NotFoundError
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from support.plumbing import find_text, refused
from support.show import show_rows

TOMBSTONE_KEYS = {
    "id", "identifier", "rev", "origin", "space", "reason", "forgottenAt", "forgottenBy", "forgottenByKind"
}


async def open_store(path: Path) -> Neo4jStore | RelateStore:
    """Connect to `NEO4J_URI` when it is set, else open an embedded Relate file at `path`."""
    if os.environ.get("NEO4J_URI"):
        return Neo4jStore.connect(
            os.environ["NEO4J_URI"],
            (os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
            os.environ.get("NEO4J_DATABASE", "neo4j"),
        )
    return await RelateStore.open(path)


async def require_empty(db: Any) -> None:
    if await db.store.read("MATCH (n) RETURN 1 AS present LIMIT 1", {}):
        raise RuntimeError("Use a fresh, empty database. No data was changed.")


async def missing(reader: Any, identifier: str, label: str = "Lookup", *, rev: int | None = None) -> str:
    """Check that a lookup answers `NotFoundError` and return its message, the identifier hidden."""
    error = await refused(label, reader.lookup(identifier, rev=rev), hide=[identifier])
    assert isinstance(error, NotFoundError)
    return str(error).replace(identifier, "<id>")


async def inventory(db: Any) -> dict[tuple[str, str], int]:
    """Count the nodes by space and label, leaving out deletion records."""
    rows = await db.store.read(
        "MATCH (n) WHERE n.space IS NOT NULL AND NOT n:Tombstone AND NOT n:Withdrawal "
        "UNWIND labels(n) AS label RETURN n.space AS space, label, count(*) AS total ORDER BY space, label", {}
    )
    return {(row["space"], row["label"]): row["total"] for row in rows}


def show_inventory(counts: Mapping[tuple[str, str], int]) -> None:
    show_rows([{"space": space, "label": label, "before": count}
               for (space, label), count in counts.items()], limit=50)


def compare(before: Mapping[tuple[str, str], int], after: Mapping[tuple[str, str], int]) -> None:
    show_rows([{"space": space, "label": label, "before": before.get((space, label), 0),
                "after": after.get((space, label), 0)}
               for space, label in sorted(before.keys() | after.keys())], limit=50)


async def shared_entities(db: Any) -> None:
    show_rows(await db.store.read(
        "MATCH (e:Entity) WHERE e.space='org:' RETURN e.name AS name, e.type AS type ORDER BY name", {}
    ), limit=50)


async def binding(db: Any, identifier: str) -> list:
    """The user a fact is bound to, and the number of Alice's summaries."""
    return await db.store.read(
        "MATCH (f:Fact {identifier:$id}), (r:Reflection {userId:'alice'}) "
        "RETURN f.boundUserId AS boundTo, count(r) AS summaries", {"id": identifier}
    )


async def restatements(db: Any, first: str, second: str) -> list:
    """The support facts from two messages that `RESTATES` connects."""
    return await db.store.read(
        "MATCH (a:Fact)-[:RESTATES]-(b:Fact), (a)-[:EXTRACTED_FROM]->(:Message {id:$a}), "
        "(b)-[:EXTRACTED_FROM]->(:Message {id:$b}) "
        "WHERE a.space='agent:support' AND b.space=a.space "
        "RETURN DISTINCT a.identifier AS first, b.identifier AS second, "
        "a.boundUserId AS boundA, b.boundUserId AS boundB, b.text AS fact",
        {"a": first, "b": second},
    )


async def sole_statements(db: Any, message_id: str) -> list:
    """The statements that no other message supports."""
    return await db.store.read(
        "MATCH (s:Statement)-[:EXTRACTED_FROM]->(:Message {id:$id}) "
        "WITH s MATCH (s)-[:EXTRACTED_FROM]->(m:Message) WITH s, count(m) AS n "
        "WHERE n=1 RETURN s.identifier AS identifier, s.text AS statement", {"id": message_id},
    )


async def entities_supported_only_by(db: Any, message_id: str) -> list:
    """The shared entities that no other message mentions or supports a relationship of."""
    mentions = await db.store.read(
        "MATCH (m:Message)-[:MENTIONS]->(e:Entity) WHERE e.space='org:' "
        "RETURN e.identifier AS identifier, e.name AS name, collect(m.id) AS messages", {}
    )
    relations = await db.store.read(
        "MATCH (e:Entity)-[r]-(:Entity) WHERE e.space='org:' "
        "RETURN e.identifier AS identifier, r.sourceMessages AS messages", {}
    )
    related = {row["identifier"] for row in relations if set(row["messages"] or []) - {message_id}}
    return [row for row in mentions
            if set(row["messages"]) == {message_id} and row["identifier"] not in related]


async def evidence(db: Any, identifier: str) -> list:
    """A fact's space, bound user and source messages."""
    return await db.store.read(
        "MATCH (s:Fact {identifier:$id}) OPTIONAL MATCH (s)-[:EXTRACTED_FROM]->(m:Message) "
        "RETURN s.space AS space, s.boundUserId AS bound, collect(m.id) AS sources", {"id": identifier}
    )


async def properties(db: Any) -> list:
    """The stored properties of every node and relationship."""
    nodes = await db.store.read("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props", {})
    edges = await db.store.read("MATCH ()-[r]->() RETURN type(r) AS edge, properties(r) AS props", {})
    return nodes + edges


async def tombstones(db: Any) -> dict[tuple[str, Any], dict]:
    """Each tombstone's properties by identifier and revision."""
    rows = await db.store.read("MATCH (t:Tombstone) RETURN properties(t) AS props", {})
    return {(row["props"]["identifier"], row["props"].get("rev")): row["props"] for row in rows}


async def interrupt_when(store: Any, call: Awaitable[Any], probe: str) -> None:
    """Await `call`, raising at the first store read after `probe` returns a row."""
    read = store.read

    async def interruptible_read(query, params):
        if await read(probe, {}):
            raise InterruptedError("Simulated interruption")
        return await read(query, params)

    with patch.object(store, "read", interruptible_read):
        try:
            await call
        except InterruptedError:
            return
    raise AssertionError("The job finished before the interruption")


async def pending_request(db: Any) -> list:
    """The erasure request saved on Alice's unfinished job."""
    return await db.store.read(
        "MATCH (j:PipelineMeta {id:'forget:alice'}) RETURN j.eraseRequestedAt AS requested, "
        "j.eraseRequestedReason AS reason, j.eraseRequestedBy AS requester", {}
    )


async def record(db: Any) -> dict:
    """Print and return Alice's erasure record."""
    [row] = await db.store.read(
        "MATCH (j:PipelineMeta {id:'forget:alice'}) RETURN j.erasedAt AS erasedAt, "
        "j.erasureReason AS erasureReason, j.erasedBy AS erasedBy, j.erasedByKind AS erasedByKind", {}
    )
    show_rows([row])
    return row


async def audit(
    db: Any, markers: Sequence[str], cut: Sequence[tuple[str, int]], *, slice_spaces: Sequence[str] | None = None
) -> None:
    """Check that no marker remains, that "alice" appears only in the expected fields and that
    the revisions in `cut` are gone, with their tombstones. Pass `slice_spaces` for a local copy,
    whose slice records also name her."""
    rows = await properties(db)
    matches = find_text(rows, markers)
    assert not any(matches.values()), matches
    retained = []
    for row in rows:
        labels = row.get("labels", [])
        props = row["props"]
        allowed = {}
        if "Tombstone" in labels:
            assert props.keys() <= TOMBSTONE_KEYS
            allowed = {"space": "user:alice", "forgottenBy": "alice"}
        elif "PipelineMeta" in labels and props["id"] == "forget:alice":
            allowed = {"id": "forget:alice"}
        elif slice_spaces is not None and "PipelineMeta" in labels and props["id"].startswith("slice:"):
            allowed = {"users": ["alice"], "spaces": list(slice_spaces)}
        for key, value in props.items():
            if find_text([{"props": value}], ["alice"])["alice"]:
                assert key in allowed and allowed[key] == value, (labels, key)
                retained.append({"record": labels[0], "property": key, "value": value})
    print("Nodes and relationships checked", len(rows))
    show_rows(retained)
    assert any(item["value"] == "forget:alice" for item in retained)
    assert set(cut) <= (await tombstones(db)).keys()
    for identifier, rev in cut:
        assert not await db.store.read(
            "MATCH (r:MemoryRevision {identifier:$id}) WHERE r.rev=$rev RETURN r.rev",
            {"id": identifier, "rev": rev},
        )
