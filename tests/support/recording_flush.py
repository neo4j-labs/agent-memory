"""Reshape recorded flush-discovery calls for the shared flush pass."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q

_BATCH = "write_batch"


def _recorded_call(item: Any) -> tuple[str, list[tuple[str, dict[str, Any]]]] | None:
    """A recorded store call, told by its tag (`RecordingStore`'s three forms: `["read" | "write",
    cypher, params]` and `["write_batch", [[cypher, params], ...]]`), as its tag and its statements;
    None for anything else."""
    if not (isinstance(item, list) and item and item[0] in ("read", "write", _BATCH)):
        return None
    pairs = item[1] if item[0] == _BATCH else [item[1:]]
    return item[0], [(cypher, params) for cypher, params in pairs]


def _share_flush_discovery(items: list[Any]) -> list[Any]:
    """The old recordings' stage-by-stage discovery reads as the shared pass now sends them.

    A pass used to read FLUSH_CONVERSATIONS for every window or unit stage, and a unit stage
    reread its upstream cursors. The stage order in the old calls marks where each pass wraps.
    Reports, writes, translated results and stored cursors are not altered here.
    """
    from neo4j_agent_memory.config import WRITE_STAGES

    out = []
    previous: str | None = None
    seen: set[str] = set()
    jobs_seen = False
    for i, item in enumerate(items):
        call = _recorded_call(item)
        if call is None:
            out.append(item)
            continue
        tag, ops = call
        if not ops:
            out.append(item)
            continue
        cypher, params = ops[0]
        if tag == "read" and cypher == Q.FLUSH_CONVERSATIONS:
            following = _recorded_call(items[i + 1]) if i + 1 < len(items) else None
            if following is not None and following[1] and following[1][0][0] == Q.FORGET_JOBS:
                following = _recorded_call(items[i + 2]) if i + 2 < len(items) else None
            stage = following[1][0][1].get("stage") if following is not None and following[0] == "read" \
                and following[1][0][0] == Q.STAGE_CURSORS else previous
            known = stage in WRITE_STAGES and previous in WRITE_STAGES
            new_pass = previous is None or stage == previous or (
                known and WRITE_STAGES.index(stage) <= WRITE_STAGES.index(previous)
            )
            if new_pass:
                seen = set()
                jobs_seen = False
                out.append(item)
            previous = stage
        elif tag == "read" and cypher == Q.FORGET_JOBS:
            if not jobs_seen:
                out.append(item)
                jobs_seen = True
        elif tag == "read" and cypher == Q.STAGE_CURSORS and previous is not None:
            stage = params["stage"]
            if stage not in seen:
                out.append(item)
                seen.add(stage)
        else:
            out.append(item)
    return out


def before_leases(calls: list[Any], expected: list[str]) -> list[Any]:
    """Check the exact additional claims and release, then compare all earlier calls unchanged.

    These scripts use the public-protocol RecordingStore, so a claim's write is
    followed by an ownership read. Each script has at most one flush with work.
    """
    from datetime import timedelta

    before, claimed = [], []
    holder = None
    iterator = iter(calls)
    for call in iterator:
        if call[0] == "write" and call[1] == Q.FLUSH_CLAIM:
            params = call[2]
            if holder is None:
                holder = params["leaseHolder"]
                assert holder
            identity = params["identity"]
            record = f"stage:{identity['stage']}:{identity['conversationId']}"
            assert params["recordId"] == record and params["leaseHolder"] == holder
            assert params["leaseUntil"] == params["now"] + timedelta(seconds=300)
            job = "forget:" + (identity["userId"] or "")
            assert params["jobId"] == job
            read = Q.FLUSH_UNIT_CLAIM_READ if identity["stage"] == "summarize" else Q.FLUSH_CLAIM_READ
            assert next(iterator) == ["read", read,
                                      {"recordId": record, "leaseHolder": holder, "jobId": job}]
            claimed.append(record)
        elif call[0] == "write_batch" and call[1] and call[1][0][0] == Q.FLUSH_GUARD:
            params = call[1][0][1]
            assert holder and params["leaseHolder"] == holder
            assert params["recordId"] in claimed and params["priorErasure"] is None
            assert params["jobId"].startswith("forget:")
            before.append(["write_batch", call[1][1:]])
        elif call[0] == "write" and call[1] == Q.FLUSH_RELEASE:
            assert holder and call[2] == {"ids": sorted(set(claimed)), "leaseHolder": holder}
            holder = None
        else:
            before.append(call)
    assert claimed == expected and holder is None
    return before


def stage_claims(stages: str, conversations: str) -> list[str]:
    return [f"stage:{stage}:{cid}" for stage in stages.split() for cid in conversations.split()]
