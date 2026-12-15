"""Checksummed slice variants for refresh and HTTP validation."""

from datetime import timedelta
from hashlib import sha256

from neo4j_agent_memory import keys
from neo4j_agent_memory._slice_format import COUNTS, encoded
from support.sync_cases import NOW


def payload(header, records):
    """A correct checksum keeps the tests exercising the other validation checks."""
    body = b"".join(encoded(r) for r in records)
    return encoded(header) + body + encoded({"t": "checksum", "sha256": sha256(body).hexdigest()})


def _fact(rows):
    return next(r["props"] for r in rows if r.get("props", {}).get("space") == "agent:desk")


def _message(rows):
    return next(r for r in rows if "Message" in r.get("labels", ()))


def _team(rows):
    return next(r["props"] for r in rows if r.get("props", {}).get("space") == "team:red")


def _edge(rows):
    return next(r for r in rows if r["t"] == "rel")


def _append(header, rows, kind, **fields):
    rows.append(dict(t=kind, **fields))
    header[COUNTS[kind]] += 1


def _tombstone(h, rows, *, revision=False, **overrides):
    fact = _fact(rows)
    fields = dict(identifier=fact["identifier"], origin=h["origin"], rev=fact["rev"] if revision else None,
                  reason="error", at=NOW)
    _append(h, rows, "tombstone", **{**fields, **overrides})


def _erasure(h, rows, user):
    _append(h, rows, "erasure", user=user, reason="error", at=NOW + timedelta(minutes=1))


def _withdrawal(h, rows, space):
    team = _team(rows)
    _append(h, rows, "withdrawal", identifier=team["identifier"], rev=team["rev"], at=NOW,
            origin=h["origin"], space=space)


HOSTILE_MUTATIONS = {
    "space-on-tombstone": lambda h, rows: _tombstone(h, rows, space="agent:desk"),
    "actor": lambda h, rows: _tombstone(h, rows, forgottenBy="reviewer"),
    "retired": _tombstone,
    "rev-retired": lambda h, rows: _tombstone(h, rows, revision=True),
    "wrong-reason": lambda h, rows: _tombstone(h, rows, reason="none"),
    "wrong-erasure": lambda h, rows: _erasure(h, rows, "lee"),
    "pre-erasure": lambda h, rows: _erasure(h, rows, "sam"),
    "withdrawn": lambda h, rows: _withdrawal(h, rows, "team:red"),
    "wrong-withdrawal": lambda h, rows: _withdrawal(h, rows, "team:blue"),
    "format": lambda h, rows: h.update(format="other"),
    "version": lambda h, rows: h.update(version=2),
    "origin": lambda h, rows: h.update(origin="store:" + keys.new_id()),
    "agent": lambda h, rows: h.update(agent="other"),
    "schema": lambda h, rows: h["meta"].update(schemaVersion=90),
    "model": lambda h, rows: h["meta"].update(embeddingModel="newer"),
    "dimensions": lambda h, rows: h["meta"].update(embeddingDimensions=1),
    "unknown-label": lambda h, rows: _message(rows)["labels"].append("Unexpected"),
    "missing-key": lambda h, rows: _message(rows).pop("key"),
    "wrong-key": lambda h, rows: _message(rows).update(key="different"),
    "unknown-prop": lambda h, rows: _message(rows)["props"].update(wrongField=1),
    "sync-state": lambda h, rows: _message(rows)["props"].update(syncState="local"),
    "user-space": lambda h, rows: _message(rows)["props"].update(space="user:lee", userId="lee"),
    "wrong-user": lambda h, rows: _message(rows)["props"].update(userId="lee"),
    "agent-space": lambda h, rows: _fact(rows).update(space="agent:other", agentId="other"),
    "wrong-agent": lambda h, rows: _fact(rows).update(agentId="other"),
    "merged-member": lambda h, rows: _fact(rows).update(mergedInto="another"),
    "empty-merge": lambda h, rows: _fact(rows).update(mergedInto=""),
    "proposal": lambda h, rows: _message(rows)["labels"].append("Proposal"),
    "previous-binding": lambda h, rows: _fact(rows).update(previousBinding="sam"),
    "review-link": lambda h, rows: _edge(rows).update(type="PROMOTED_FROM"),
    "binding": lambda h, rows: _fact(rows).update(boundUserId="lee"),
    "team-space": lambda h, rows: _team(rows).update(space="team:blue", teamId="blue"),
    "served-user": lambda h, rows: _team(rows).update(forUserId="sam"),
    "wrong-team": lambda h, rows: _team(rows).update(teamId="blue"),
    "space-header": lambda h, rows: h["spaces"].append("agent:other"),
    "embedding": lambda h, rows: _fact(rows).update(embedding=[1.0]),
    "dangling": lambda h, rows: _edge(rows).update(target="absent"),
    "unknown-relation": lambda h, rows: _edge(rows).update(type="NONE"),
    "count": lambda h, rows: h.update(nodes=h["nodes"] + 1),
    "budget": lambda h, rows: h["budget"].update(max_items=0),
    "byte-budget": lambda h, rows: h["budget"].update(max_bytes=1),
    "identifier": lambda h, rows: _fact(rows).pop("identifier"),
    "revision": lambda h, rows: _fact(rows).pop("rev"),
    "old": lambda h, rows: h.update(issuedAt=NOW - timedelta(days=1)),
    "expired": lambda h, rows: h.update(issuedAt=NOW - timedelta(days=1), expiresAt=NOW),
    "incomplete": lambda h, rows: h.update(complete=False),
}


def tamper(case, header, records):
    HOSTILE_MUTATIONS[case](header, records)
