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
