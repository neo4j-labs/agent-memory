"""All curation discovery and administration shapes for the EXPLAIN gate."""

from neo4j_agent_memory.forgetting import _removal_checks
from neo4j_agent_memory.stores.base import abort_on_refusal
from neo4j_agent_memory.write import (
    curation_candidates as candidates, curation_cursor as cursor, curation_eligibility as eligibility,
    curation_queries as queries, remove_contributions,
)


def curation_targets():
    params = dict(full=False, end="curate:Statement;", prefix="curate:Statement:", config="v", review="review", auto="auto",
                  groups=["group"], tokens=["token"], rows=[{"id": "id"}], keys=["id"])
    for (kind, narrow), text in cursor.DROPS.items():
        yield "CURATION_DROPS", kind + (" scoped" if narrow else ""), text, {
            **params, "agent": "a", "viewer": "u", "run": "r", "wide": False}
    for name in ("CHANGES", "GONE", "RELATED"):
        for kind, text in getattr(cursor, name).items():
            yield "CURATION_" + name, kind, text, params
    for name in ("SAVE", "REMOVE"):
        yield "CURATION_" + name, "as written", getattr(cursor, name), params

    params.update(ids=["id"], entities=["id"], names=["name"], slots=[{"subject": "s", "predicate": "p"}], strip=[","])
    for name, statements in (("_STATEMENTS", candidates._STATEMENTS), ("_OWNERS", eligibility._OWNERS),
                             ("_SUMMARIES", candidates._SUMMARIES), ("_PENDING", candidates._PENDING)):
        for kind, text in statements.items():
            yield "CURATION" + name, kind, text, params
    for name in ("_ABOUT", "_LINKED", "_UNLINKED"):
        yield "CURATION" + name, "as written", getattr(candidates, name), params
    yield "CURATION_JOBS", "as written", queries.CHECK_JOBS, {
        "jobs": [{"id": "forget:alice", "erasedAt": None, "generation": 0}]}
    charge = {"id": "quota", "limit": 1, "amount": 1}
    yield "CURATION_CHARGE", "automatic", queries.CHARGE, charge
    yield "CURATION_CHARGE", "review", queries.REVIEW_CHARGE, {**charge, "proposal": "new"}
    values = {"ids": ["id"], "expected": {"id": {"identifier": "i", "key": "k", "rev": "r", "mergedInto": None,
                                                "versions": [], "sources": [], "members": []}}}
    yield "CURATION_REMOVAL", "contributions", remove_contributions._CHECK, values
    yield "CURATION_REMOVAL", "contributions batch", abort_on_refusal(remove_contributions._CHECK, ("stale",)), values
    for label in dict.fromkeys(queries.LABELS.values()):
        item = dict(label=label, id="id", identifier="identifier", rev="r", space="org:")
        for guard, values in _removal_checks([item], []):
            shape = "membership" if "members" in values else label
            yield "CURATION_REMOVAL", shape, guard, values
            yield "CURATION_REMOVAL", shape + " batch", abort_on_refusal(guard, ("stale",)), values
        for compared in (False, True) if label == "Statement" else (False,):
            for publishing in (False, True):
                guard = queries.source_guard(label, compared=compared, publishing=publishing)
                shape = label + (" compared" if compared else "") + (" publish" if publishing else "")
                yield "CURATION_SOURCE", shape, guard, {
                    "revisions": [{"id": "id", "rev": "r"}], "compared": ["id"] if compared else []}
        for replace in (False, True):
            yield "CURATION_WRITE", label + (" replace" if replace else ""), queries.proposal_write(label, replace), {
                "id": "new", "item": "id", "members": [{"id": "id", "rev": "r"}], "redacted": True,
                "fields": {"status": "proposed"}, "prior": "old", "expected": {"id": "old", "status": "proposed"}}
    params.update(id="id", inputs="{}", revs=["r"], reason="redaction failed", text="safe")
    yield "PUBLICATION_PENDING", "summary", queries.PENDING_DECISION, params
    yield "PUBLICATION_PENDING", "fact", queries.PENDING_DECISION, {**params, "text": None}
    yield "PUBLICATION_INVALIDATE", "summary", queries.INVALIDATE, params
    yield "PUBLICATION_DECIDE", "as written", queries.DECIDE, {"id": "id", "decision": {"status": "rejected"}}
