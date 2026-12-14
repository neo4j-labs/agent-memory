"""The read side of retention, and the internal audit and undo.

Not `Memory.forget`: nothing here deletes anything. The `retention` step of `flush()`
(`write/retention.py`) demotes and archives items; this module is what `context()` and
`search()` do with those states, the retention recency term, the in-process record of what
`context()` showed, and the four functions behind `memory.retention` (ADR 0114): `archived`,
`reinstate`, `release` and `clear_states` (`memory.retention.clear`).
Imported only while a value that needs it is on, or when `memory.retention` is first used; it
imports no engine package. `Retained`, what `archived` returns, is defined in `models`, so the
package exports it without importing this module (a star-import included).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.models import Context, Hit, LegReport, Retained  # Retained: defined there, exported eagerly
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory._forget import ErasureVersion
    from neo4j_agent_memory.memory import Memory, _Commit
    from neo4j_agent_memory.stores.base import GraphStore

MARK = " (archived)"  # ADR 0112: what a line whose first source is archived ends with
DEMOTED, ARCHIVED, KEPT = "demoted", "archived", "kept"
DAY = 86400.0
_OF = {"message": Q.RETENTION_OF_MESSAGES, "statement": Q.RETENTION_OF_STATEMENTS,
       "observation": Q.RETENTION_OF_OBSERVATIONS, "fact": Q.RETENTION_OF_STATEMENTS,
       "preference": Q.RETENTION_OF_STATEMENTS}


async def states_of(store: GraphStore, scope: Scope, kind: str, ids: Sequence[str]) -> dict[str, tuple[Any, Any]]:
    """The stored state and touch time of each of `ids` of one kind, the scope user's only."""
    if not ids:
        return {}
    rows = await store.read(_OF[kind], {"ids": list(dict.fromkeys(ids)), "userId": scope.params()["userId"]})
    return {row["id"]: (row["state"], row["at"]) for row in rows}


class View:
    """The states and touch times of one `context()` call's candidates, read once per id."""

    def __init__(self, memory: Memory, scope: Scope) -> None:
        self.memory, self.scope = memory, scope
        self.config = memory.config.context
        self.mode = self.config.retention  # ignore, apply or include
        self.filters = self.mode == "apply"
        self._cache: dict[str, dict[str, tuple[Any, Any]]] = {}
        self.dropped: dict[str, int] = {}
        self.short: dict[str, list[str]] = {}
        self.marked: dict[str, int] = {}
        self.timed: dict[str, int] = {}
        self._ref: Any = ...

    async def load(self, kind: str, ids: Sequence[str]) -> None:
        cache = self._cache.setdefault(kind, {})
        new = [i for i in dict.fromkeys(ids) if i not in cache]
        if new:
            found = await states_of(self.memory.store, self.scope, kind, new)
            for i in new:
                cache[i] = found.get(i, (None, None))

    def state(self, kind: str, i: str) -> Any:
        return self._cache.get(kind, {}).get(i, (None, None))[0]

    def is_archived(self, kind: str, i: str) -> bool:
        return self.mode != "ignore" and self.state(kind, i) == ARCHIVED

    async def keep_rows(self, kind: str, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
        """Rows without the archived ones under "apply"; under "include" each archived row is
        marked (`_retentionMark`, which a statement line carries into its rendering)."""
        if self.mode == "ignore" or not rows:
            return list(rows)
        await self.load(kind, [row["id"] for row in rows])
        if self.filters:
            kept = [row for row in rows if self.state(kind, row["id"]) != ARCHIVED]
            self.dropped[kind] = self.dropped.get(kind, 0) + len(rows) - len(kept)
            return kept
        for row in rows:
            if self.state(kind, row["id"]) == ARCHIVED and isinstance(row, dict):
                row["_retentionMark"] = MARK
        return list(rows)

    async def legs(self, kind: str, legs: Sequence[tuple[str, list[dict]]], depth: int,
                   depths: Mapping[str, int] | None = None) -> list[tuple[str, list[dict]]]:
        """Each over-fetched leg without its archived rows, cut to its depth."""
        out = []
        for leg, rows in legs:
            want = (depths or {}).get(leg, depth)
            kept = (await self.keep_rows(kind, rows))[:want]
            if self.filters and len(kept) < want and len(rows) > len(kept):
                self.short.setdefault(kind, []).append(f"{leg} {len(kept)} of {want}")
            out.append((leg, kept))
        return out

    async def refill(self, kind: str, legs: Sequence[tuple[str, list[dict]]], reports: Sequence[LegReport], depth: int,
                     depths: Mapping[str, int] | None, deeper: Any) -> tuple[list[tuple[str, list[dict]]], list[LegReport]]:
        """The legs without their archived rows. Only when a leg lost
        some, the legs are asked again `retention_overfetch` times as deep (`deeper(o)`), and
        cut back to their depths, so with nothing archived the legs are exactly as without retention."""
        before = self.dropped.get(kind, 0)
        cut = await self.legs(kind, legs, depth, depths)
        lost = any(len(after) < len(before) for (_, before), (_, after) in zip(legs, cut))
        o = self.config.retention_overfetch
        if not lost or o <= 1:
            return cut, list(reports)
        self.short.pop(kind, None)
        more, more_reports = await deeper(o)
        self.dropped[kind] = before  # counted again over the deeper legs
        return await self.legs(kind, more, depth, depths), list(more_reports)

    async def reference(self) -> datetime | None:
        """The recency term's reference: the user's latest message time, bounded by the clock, or the clock."""
        if self._ref is ...:
            now = self.memory._now()
            if self.config.recency_reference == "clock":
                self._ref = now
            else:
                cypher = Q.for_user(self.scope, user=Q.RECENCY_REFERENCE_USER, shared=Q.RECENCY_REFERENCE_SHARED)
                rows = await self.memory.store.read(cypher, {"userId": self.scope.params()["userId"]} if not self.scope.shared else {})
                latest = rows[0]["reference"] if rows else None
                self._ref = min(latest, now) if isinstance(latest, datetime) else None
        return self._ref

    async def rank(self, kind: str, hits: list[Hit]) -> list[Hit]:
        """The archived filter, the demotion and the recency term over one fused list:
        `s_i = f_i / (rrf_k + i) + R_i`, ties in the fused order."""
        if not hits:
            return hits
        if self.mode != "ignore" or self.config.recency:
            await self.load(kind, [hit.id for hit in hits])
        if self.filters:
            before = len(hits)
            hits = [hit for hit in hits if self.state(kind, hit.id) != ARCHIVED]
            self.dropped[kind] = self.dropped.get(kind, 0) + before - len(hits)
        k = self.config.rrf_k
        factor = self.config.retention_demote_factor
        lowered = {DEMOTED, ARCHIVED} if self.mode == "include" else {DEMOTED}
        ref = await self.reference() if self.config.recency else None
        weight, half = self.config.recency_weight, self.config.recency_half_life_days
        timed = 0
        scored = []
        for rank, hit in enumerate(hits, start=1):
            if self.mode == "include" and isinstance(hit.item, dict) and self.state(kind, hit.id) == ARCHIVED:
                hit.item["_retentionMark"] = MARK  # a statement line carries it into its rendering
            f = factor if self.mode != "ignore" and self.state(kind, hit.id) in lowered else 1.0
            r = 0.0
            if ref is not None:
                at = self._cache.get(kind, {}).get(hit.id, (None, None))[1]
                if isinstance(at, datetime):
                    timed += 1
                    r = weight * 0.5 ** (max(0.0, (ref - at).total_seconds() / DAY) / half) / (k + 1)
            scored.append((-(f / (k + rank) + r), rank, hit))
        if self.config.recency:
            self.timed[kind] = timed
        scored.sort(key=lambda t: (t[0], t[1]))
        return [hit for _, _, hit in scored]

    async def filter_hits(self, kind: str, hits: list[Hit]) -> list[Hit]:
        """The archived hits of a list fused elsewhere (the Outline's fusion), left out under "apply"."""
        if not self.filters or not hits:
            return hits
        await self.load(kind, [hit.id for hit in hits])
        kept = [hit for hit in hits if self.state(kind, hit.id) != ARCHIVED]
        self.dropped[kind] = self.dropped.get(kind, 0) + len(hits) - len(kept)
        return kept

    def message_mark(self, i: str) -> str:
        return MARK if self.mode == "include" and self.state("message", i) == ARCHIVED else ""

    def archived_shown(self, sections: Sequence[Any]) -> bool:
        """Under "include", whether a line of these sections carries the mark: a statement or
        message line whose first source is archived, or a contradiction line with an archived side.
        Decided from the states this view read, never from the text, so stored text cannot add the
        guidance note's sentence for the mark."""
        if self.mode != "include":
            return False
        for section in sections:
            for line in section.lines:
                if not line.sources:
                    continue
                if line.kind == "message":
                    marked = [("message", line.sources[0])]
                elif line.kind == "statement":
                    marked = [("statement", line.sources[0])]
                elif line.kind == "contradiction":
                    marked = [("statement", i) for i in line.sources[:2]]
                else:
                    # An entity line's facts and the Outline's lines carry no archived mark, so
                    # they never call for its sentence.
                    continue
                if any(self.state(kind, i) == ARCHIVED for kind, i in marked):
                    return True
        return False

    def count_marks(self, sections: Sequence[Any]) -> None:
        """Under "include", the lines marked, by the kind of their first source."""
        if self.mode != "include":
            return
        for section in sections:
            for line in section.lines:
                if line.text.endswith(MARK):
                    kind = "statement" if line.kind == "statement" else "message"
                    self.marked[kind] = self.marked.get(kind, 0) + 1

    def reports(self) -> list[LegReport]:
        out = []
        if self.mode != "ignore":
            for kind in sorted(set(self._cache) | set(self.dropped)):
                hits = self.marked.get(kind, 0) if self.mode == "include" else self.dropped.get(kind, 0)
                short = self.short.get(kind)
                out.append(LegReport(kind, "retention", "ran", hits,
                                     reason=("short: " + ", ".join(short)) if short else None))
        if self.config.recency:
            for kind in sorted(self.timed):
                if self._ref is None:
                    out.append(LegReport(kind, "recency", "skipped", reason="the scope has no message with a time"))
                else:
                    out.append(LegReport(kind, "recency", "ran", self.timed[kind]))
        return out


def recording(memory: Memory) -> bool:
    """`context()` records what it showed only on a writable Memory with both values on."""
    config = memory.config.retention
    return config.record_retrievals and config.enabled and not memory.read_only


async def capture(memory: Memory, scope: Scope, read: Callable[[], Awaitable[Context]], hidden: Context) -> Context:
    if scope.shared or not recording(memory):
        return await read()
    version = await memory._forget.version(scope.user_id)
    if version is None:
        return hidden
    context = await read()
    if await memory._forget.version(scope.user_id) != version:
        return hidden
    record(memory, scope, context, version)
    return context


def record(memory: Memory, scope: Scope, context: Context, version: ErasureVersion) -> None:
    """Add the returned context's line sources to the in-process buffer (no store call)."""
    if scope.shared:
        return  # the shared scope is never subject to retention
    if memory._retrievals is None:
        memory._retrievals = {}
    buffer = memory._retrievals
    entry = buffer.get(scope.user_id)
    if entry is None or entry["version"] != version:
        entry = buffer[scope.user_id] = {"version": version, "reads": 0, "ids": {}}
    entry["reads"] += 1
    at = memory._now() if memory.config.retention.reference == "clock" else None
    cap = memory.config.retention.buffer_ids
    held = sum(len(e["ids"]) for e in buffer.values())
    for section in context.sections:
        for line in section.lines:
            for i in line.sources:
                old = entry["ids"].get(i)
                if old is None:
                    if held >= cap:
                        memory._retrievals_dropped += 1
                        continue
                    held += 1
                    old = (0, None)
                newest = at if old[1] is None or (at is not None and at > old[1]) else old[1]
                entry["ids"][i] = (old[0] + 1, newest)


async def archived_ids(store: GraphStore, scope: Scope, kind: str, ids: Sequence[str]) -> set[str]:
    """`search.exclude_archived`: which of `ids` are archived."""
    found = await states_of(store, scope, kind, ids)
    return {i for i, (state, _) in found.items() if state == ARCHIVED}


# --- Audit and undo, public as `memory.retention` (ADR 0114) -------------------------------------------


_LABELS = {"message": "Message", "statement": "Statement", "observation": "Observation"}


def _user(scope: Scope) -> dict[str, Any]:
    if scope.shared:
        raise ValueError("the shared scope is never subject to retention: give a Scope with a user")
    return {"userId": scope.user_id, "conversationId": scope.conversation_id}


async def archived(memory: Memory, scope: Scope, *, states: Sequence[str] = (ARCHIVED, DEMOTED),
                   kinds: Sequence[str] = ("message", "statement", "observation"), limit: int = 100) -> list[Retained]:
    """The scope user's items in the given states, newest `since` first, at most `limit` per kind;
    with a conversation in the scope, only that conversation's items."""
    owner = scope.params() if memory.config.agents.enabled else _user(scope)
    params = {**owner, "states": list(states), "limit": int(limit)}
    out: list[Retained] = []
    for kind in kinds:
        for row in await memory.store.read(Q.RETENTION_LIST[_LABELS[kind]], params):
            out.append(Retained(row["id"], kind, row["state"], row["reason"], row["policy"], row["since"],
                                row["decidedAt"], row["touchedAt"], int(row["retrievals"] or 0), row["retrievedAt"],
                                row["conversationId"]))
    return out


async def _owned(memory: Memory, scope: Scope, ids: Sequence[str]) -> dict[str, list[tuple[str, Any]]]:
    params = {**_user(scope), "conversationId": None, "ids": list(dict.fromkeys(ids))}
    return {label: [(row["id"], row["state"]) for row in await memory.store.read(Q.RETENTION_OWNED[label], params)]
            for label in _LABELS.values()}


async def _since(memory: Memory, scope: Scope) -> datetime:
    now = memory._now()
    if memory.config.retention.reference == "clock":
        return now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = await memory.store.read(Q.RECENCY_REFERENCE_USER, {"userId": scope.user_id})
    latest = rows[0]["reference"] if rows else None
    return min(latest, now) if isinstance(latest, datetime) else now


def _invalidate(scope: Scope) -> tuple[str, Mapping[str, Any]]:
    from neo4j_agent_memory.write.analyse import record_id

    return Q.RETENTION_RECORD_INVALIDATE, {"recordId": record_id("retention", scope.user_id)}


async def _change(memory: Memory, scope: Scope, ids: Sequence[str], statements: Mapping[str, str], pick: Any,
                  extra: Mapping[str, Any], commit: _Commit) -> int:
    async with memory._flush_lock():
        owned = await _owned(memory, scope, ids)
        ops: list[tuple[str, Mapping[str, Any]]] = []
        n = 0
        for label, rows in owned.items():
            chosen = [{"id": i} for i, state in rows if pick(state)]
            if chosen:
                ops.append((statements[label], {"userId": scope.user_id, "rows": chosen, **extra}))
                n += len(chosen)
        if ops:
            await commit([*ops, _invalidate(scope)])
        return n


async def reinstate(memory: Memory, scope: Scope, ids: Sequence[str], commit: _Commit) -> int:
    """Mark the scope user's given items as kept. Returns how many were set."""
    _user(scope)
    since = await _since(memory, scope)
    return await _change(memory, scope, ids, Q.RETENTION_KEEP, lambda state: state != KEPT,
                         {"since": since, "now": memory._now()}, commit)


async def release(memory: Memory, scope: Scope, ids: Sequence[str], commit: _Commit) -> int:
    """Give the scope user's given kept items back to the policies."""
    return await _change(memory, scope, ids, Q.RETENTION_RELEASE, lambda state: state == KEPT, {}, commit)


async def clear_states(memory: Memory, scope: Scope, commit: _Commit) -> int:
    """Remove every state except kept from the scope user's items."""
    params = _user(scope)
    held = []
    for label in _LABELS.values():
        held += [row["id"] for row in await memory.store.read(Q.RETENTION_HELD[label], {**params, "conversationId": None})]
    return await _change(memory, scope, held, Q.RETENTION_UNSET, lambda state: state in (DEMOTED, ARCHIVED), {}, commit)
