"""Apply validation runs before the first mutation, even for a syntactically valid file."""

import copy
from datetime import timedelta
from hashlib import sha256

import pytest

from neo4j_agent_memory import LocalStoreError, keys
from neo4j_agent_memory._slice_format import encoded, read
from support.recording import dump
from test_slices_apply import cache
from test_slices_export import NOW, seed, server, session


def _payload(header, records):
    """A correct checksum keeps the tests exercising the other validation checks."""
    body = b"".join(encoded(r) for r in records)
    return encoded(header) + body + encoded({"t": "checksum", "sha256": sha256(body).hexdigest()})


def _tamper(case, h, rows):
    fact = next(r["props"] for r in rows if r.get("props", {}).get("space") == "agent:desk")
    message = next(r for r in rows if "Message" in r.get("labels", ()))
    team = next(r["props"] for r in rows if r.get("props", {}).get("space") == "team:red")
    edge = next(r for r in rows if r["t"] == "rel")
    tombstone = dict(t="tombstone", identifier=fact["identifier"], origin=h["origin"], rev=None,
                     reason="error", at=NOW)
    if case in ("space-on-tombstone", "actor", "retired", "rev-retired", "wrong-reason"):
        if case == "space-on-tombstone":
            tombstone.update(space="agent:desk")
        elif case == "actor":
            tombstone.update(forgottenBy="reviewer")
        elif case == "rev-retired":
            tombstone.update(rev=fact["rev"])
        elif case == "wrong-reason":
            tombstone.update(reason="none")
        rows.append(tombstone)
        h["tombstones"] += 1
    elif case in ("wrong-erasure", "pre-erasure"):
        user = "lee" if case == "wrong-erasure" else "sam"
        rows.append(dict(t="erasure", user=user, reason="error", at=NOW + timedelta(minutes=1)))
        h["erasures"] += 1
    elif case in ("withdrawn", "wrong-withdrawal"):
        rows.append(dict(t="withdrawal", identifier=team["identifier"], rev=team["rev"], at=NOW,
                         origin=h["origin"], space="team:red" if case == "withdrawn" else "team:blue"))
        h["withdrawals"] += 1
    else:
        mutate = {
            "format": lambda: h.update(format="other"),
            "version": lambda: h.update(version=2),
            "origin": lambda: h.update(origin="store:" + keys.new_id()),
            "agent": lambda: h.update(agent="other"),
            "schema": lambda: h["meta"].update(schemaVersion=90),
            "model": lambda: h["meta"].update(embeddingModel="newer"),
            "dimensions": lambda: h["meta"].update(embeddingDimensions=1),
            "unknown-label": lambda: message["labels"].append("Unexpected"),
            "missing-key": lambda: message.pop("key"),
            "wrong-key": lambda: message.update(key="different"),
            "unknown-prop": lambda: message["props"].update(wrongField=1),
            "sync-state": lambda: message["props"].update(syncState="local"),
            "user-space": lambda: message["props"].update(space="user:lee", userId="lee"),
            "wrong-user": lambda: message["props"].update(userId="lee"),
            "agent-space": lambda: fact.update(space="agent:other", agentId="other"),
            "wrong-agent": lambda: fact.update(agentId="other"),
            "merged-member": lambda: fact.update(mergedInto="another"),
            "empty-merge": lambda: fact.update(mergedInto=""),
            "proposal": lambda: message["labels"].append("Proposal"),
            "previous-binding": lambda: fact.update(previousBinding="sam"),
            "review-link": lambda: edge.update(type="PROMOTED_FROM"),
            "binding": lambda: fact.update(boundUserId="lee"),
            "team-space": lambda: team.update(space="team:blue", teamId="blue"),
            "wrong-team": lambda: team.update(teamId="blue"),
            "space-header": lambda: h["spaces"].append("agent:other"),
            "embedding": lambda: fact.update(embedding=[1.0]),
            "dangling": lambda: edge.update(target="absent"),
            "unknown-relation": lambda: edge.update(type="NONE"),
            "count": lambda: h.update(nodes=h["nodes"] + 1),
            "budget": lambda: h["budget"].update(max_items=0),
            "byte-budget": lambda: h["budget"].update(max_bytes=1),
            "identifier": lambda: fact.pop("identifier"),
            "revision": lambda: fact.pop("rev"),
            "old": lambda: h.update(issuedAt=NOW - timedelta(days=1)),
            "expired": lambda: h.update(issuedAt=NOW - timedelta(days=1), expiresAt=NOW),
            "incomplete": lambda: h.update(complete=False),
        }
        mutate[case]()


HOSTILE_CASES = [
    ("format", "version", "incomplete"),
    ("origin", "agent"),
    ("schema", "model", "dimensions"),
    ("unknown-label", "missing-key", "wrong-key"),
    ("unknown-prop", "sync-state", "merged-member", "empty-merge", "proposal", "previous-binding", "review-link"),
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
        _tamper(case, h, rows)
        path.write_bytes(_payload(h, rows))
        with pytest.raises(LocalStoreError):
            await cache.slices.apply(path)
        assert path.exists() and await dump(cache.store) == before, case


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
