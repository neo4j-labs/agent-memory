"""EXPLAIN all server slice reads, including the UNION arms hidden by Relate's CALL operator."""

from datetime import UTC, datetime

from neo4j_agent_memory import _slice_queries as S, forgetting, queries as Q
from neo4j_agent_memory._scope_filter import SpaceFilter
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.slices import RELATIONSHIPS
from neo4j_agent_memory.stores.base import abort_on_refusal


def slice_targets():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    params = dict(agent="a", epoch=now, limit=S.PAGE, ids=["u7-c1"], keys=["u7-c1"],
                  targets=["u7-c1"], wire=list(RELATIONSHIPS), runs=["user:u7"], personal=["user:u7"], spaces=["team:t"],
                  skip=0, boost=0, score=0, stamp=now, kind="Statement", key="u7-c1", since=now, at=now)
    yield "slice.withdrawals", "shared", S.WITHDRAWALS, params
    job = {"jobId": "forget:u7"}
    yield "slice.jobs", "as written", forgetting.JOB_READ, {"ids": [job["jobId"]]}
    yield "slice.origin", "as written", S.GUARD_ORIGIN, {"origin": "store:test"}
    for name, query in (("mark", S.MARK), ("release", S.RELEASE)):
        yield "slice." + name, "as written", query, {"jobs": [{"id": job["jobId"]}], "token": "sl-test"}
    yield "slice.admission", "as written", Q.FORGET_PUBLICATION_GUARD, job
    yield "slice.admission", "wrapper", abort_on_refusal(Q.FORGET_PUBLICATION_GUARD, ("publishing",)), job

    for tier in S.TIERS:
        for mentions in (False, True):
            for after in (False, True):
                visible = S.workspace()
                query = S.ranked(tier, visible, mentions=mentions, after=after)
                shape = tier[0] + (" mentions" if mentions else "") + (" after" if after else "")
                yield "slice.rank", shape, query, {**params, **visible.params}
        if len(tier) > 1:
            for label in tier:
                visible = S.workspace()
                query = S.rank_arm(label, visible, union=True)
                yield "slice.arm", label, query, {**params, **visible.params}

    for label in ("Observation", "Reflection"):
        visible = S.workspace()
        query = S.source_ids(label, visible)
        yield "slice.source", label, query, {**params, **visible.params}
    for field in ("id", "identifier"):
        yield "slice.forward", field, S.forwarding(field), params
        for label in S.PIN_LABELS:
            if field == "identifier" and label not in v2.MEMORY_LABELS:
                continue
            visible = S.workspace()
            query = S.pin(label, field, visible)
            yield "slice.pin", f"{label} {field}", query, {**params, **visible.params}

    for label in S.ORDER:
        yield "slice.emit", label, S.links(label, incoming=False, emit=True), params
        for incoming in (False, True):
            direction = " in" if incoming else " out"
            if label in S.PIN_LABELS:
                yield "slice.links", label + direction, S.links(label, incoming=incoming, emit=False), params
            if incoming or label in ("Entity", "Skill", "SkillVersion"):
                visible = S.workspace()
                query = S.group(label, visible, incoming=incoming)
                yield "slice.group", label + direction, query, {**params, **visible.params}

    for suffix in ("", " LIMIT $ceiling"):
        end = " limited" if suffix else ""
        for i, clause in enumerate(S.METADATA):
            yield "slice.metadata", str(i) + end, S.expand(clause) + suffix, {**params, "ceiling": 50}
        for label in S.CHILDREN:
            yield "slice.child", label + end, S.expand(S.children(label)) + suffix, {**params, "ceiling": 50}
        for pool, labels in (("user:*", S.PERSONAL), ("team:*", S.TEAM), ("agent:a", S.AGENT)):
            for label in labels:
                for bound in (((), ("u7",)) if pool == "agent:a" else ((),)):
                    for vectors in ((False, True) if pool == "user:*" else (True,)):
                        visible = SpaceFilter({label: (pool,)}, bound, set(), None)
                        query = S.required(label, visible, vectors=vectors, exact_spaces=pool != "agent:a")
                        shape = pool[:pool.index(":")] + " " + label + (" bound" if bound else "")
                        shape += "" if vectors else " no vectors"
                        yield "slice.required", shape + end, query + suffix, {**params, **visible.params, "ceiling": 50}
