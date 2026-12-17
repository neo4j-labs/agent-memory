"""Rank and budget complete workspace groups in bounded pages."""

from __future__ import annotations

import asyncio
import os
from collections import defaultdict
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory import _slice_queries as S, forgetting, keys, queries as Q
from neo4j_agent_memory._file_io import file_call, finish
from neo4j_agent_memory._scope_filter import SpaceFilter, distinct_spaces
from neo4j_agent_memory._slice_format import (
    FORMAT, GRAPH_VECTORS, RESERVED, VERSION, encoded, exact_ids, pin_id, require,
    staged, string, write,
)
from neo4j_agent_memory.errors import LocalStoreError, ReadOnlyError, ScopeError, StoreError, VisibilityError
from neo4j_agent_memory.namespaces._run_read import batches
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.erasure_records import erasure_id
from neo4j_agent_memory.schema.manager import transfer_schema
from neo4j_agent_memory.slices import SliceBudget, SliceInfo
from neo4j_agent_memory.schema.slices import LABELS, RELATIONSHIPS
from neo4j_agent_memory.spaces import _agent_wide, _check_agents, check
from neo4j_agent_memory.stores.base import GuardRefused, PropertyProjection, is_read_only, write_guarded

if TYPE_CHECKING:
    from pathlib import Path

    from neo4j_agent_memory.config import SlicesConfig
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import SessionContext


def _authorize(context: SessionContext, users: tuple[str, ...], *, programmatic: bool) -> set[str]:
    if not string(context.agent_id):
        raise VisibilityError("a slice requires an agent")

    def workspace() -> None:
        check(context, "read", "org:")
        check(context, "read", "agent:" + context.agent_id)

    def personal() -> None:
        try:
            for user in users:
                check(context, "write", "user:" + user)
        except VisibilityError:
            if programmatic:
                raise ScopeError("requested user is outside the agent's authorized set") from None
            raise

    requirements = (personal, workspace) if programmatic else (workspace, personal)
    for require_grant in requirements:
        require_grant()
    return {g.space for g in context.grants if g.space.startswith("team:") and g.permission in ("read", "write")}


class _NonWorkspaceLimit(LocalStoreError):
    """A safe, actionable refusal the reference server can return to the client."""


async def _erasures(memory: Memory, users: Sequence[str]) -> list[dict]:
    return [row for chunk in batches(users) for row in await forgetting.erasure_evidence(memory, chunk)]


async def _deletions(memory: Memory, header: dict) -> list[dict]:
    # One extra day covers skew at the boundary of the server's retention window.
    at = header["issuedAt"]
    since = at - timedelta(days=memory.config.slices.ttl_days + 1)
    records = [dict(t="tombstone", identifier=t.identifier, rev=t.rev, origin=t.origin, reason=t.reason,
                    at=t.forgotten_at)
               for chunk in batches(header["spaces"])
               async for t in forgetting.tombstones(memory, spaces=chunk, since=since)
               if t.forgotten_at <= at]
    if len(header["spaces"]) > 1000:
        records.sort(key=lambda r: (r["at"], r["identifier"], r["rev"] is None, r["rev"]))
    for spaces in batches(s for s in header["spaces"] if s.startswith(("org:", "team:"))):
        rows = await memory._read(S.WITHDRAWALS, {"spaces": spaces, "since": since, "at": at})
        records.extend(dict(t="withdrawal", **r) for r in rows)
    records.extend(dict(t="erasure", **r) for r in await _erasures(memory, header["users"]))
    return records


def _node(row: dict) -> tuple[tuple[str, str], dict]:
    labels = sorted(row["labels"])
    label = Q.primary_label(labels)
    allowed = set().union(*(LABELS[name] for name in labels)) - RESERVED
    props = {k: v for k, v in row.pop("props").items() if k in allowed and v is not None}
    if label in v2.MEMORY_LABELS:
        props.setdefault("parentRevs", [])
    key = props[Q.snapshot_key(label)]
    return (label, key), dict(t="node", labels=labels, key=key, props=props)


def _charge(node: dict) -> int:
    """Keep the exact budgeted line after redaction, releasing decoded text vectors."""
    line = encoded(node)
    # Pins, link emission and graph dimension checks still need these fields.
    node["props"] = {k: v for k, v in node["props"].items() if k in ("space", "identifier") or k in GRAPH_VECTORS}
    node["line"] = line
    return len(line)


class _Selection:
    def __init__(self, memory: Memory, header: dict):
        self.memory = memory
        self.header = header
        self.personal = [s for s in header["spaces"] if s.startswith("user:")]
        # For an oversized custom vocabulary leave all filtering to _link.
        wire = RELATIONSHIPS.keys() | set(memory.config.long_term.allowed_relations)
        self.wire = sorted(wire) if len(wire) <= 1000 else []
        self.nodes = {}
        self.taken = set()
        self.size = 0

    async def _required(self, query: str, params: dict) -> None:
        ceiling = self.memory.config.slices.max_non_workspace_items
        if ceiling is not None:
            # One extra distinct node proves overflow. Unbound agent items can
            # occur in every user batch, so allow for already selected keys.
            query += " LIMIT $ceiling"
            params = {**params, "ceiling": ceiling + 1}
        for row in await self.memory._read(PropertyProjection(query), params):
            key, node = _node(row)
            self.nodes[key] = node
            if ceiling is not None and len(self.nodes) > ceiling:
                raise _NonWorkspaceLimit("Required records exceed slices.max_non_workspace_items. "
                                         "Select fewer users or ask the server operator to raise the limit.")

    async def _outside(self, agent_metadata: bool) -> None:
        agent = self.header["agent"]
        teams = [s for s in self.header["spaces"] if s.startswith("team:")]
        for pool, labels, spaces in (("user:*", S.PERSONAL, self.personal), ("team:*", S.TEAM, teams)):
            for chunk in batches(spaces):
                for label in labels:
                    visible = SpaceFilter({label: (pool,)}, (), set(), None)
                    vectors = pool != "user:*" or self.header["personalVectors"]
                    query = S.required(label, visible, vectors=vectors, exact_spaces=True)
                    await self._required(query, {**visible.params, "agent": agent, "spaces": chunk})
        for users in batches(self.header["users"]) if self.header["users"] else ((),):
            for label in S.AGENT:
                visible = SpaceFilter({label: ("agent:" + agent,)}, tuple(users), set(), None)
                query = S.required(label, visible, vectors=True, exact_spaces=False)
                await self._required(query, visible.params)
        if agent_metadata:
            for clause in S.METADATA:
                await self._required(S.expand(clause), {"agent": agent})
        for label in S.CHILDREN:
            for ids in batches([i for kind, i in self.nodes if kind == label]):
                await self._required(S.expand(S.children(label)), {"ids": ids})
        await self._sources(self.nodes)

    async def _sources(self, nodes: dict) -> None:
        """Check sources against the authorized selection, including eligible summaries outside the budget."""
        claims = [node["props"] for (label, _), node in nodes.items()
                  if label in ("Statement", "Observation", "Reflection")]
        for p in claims:
            for field, source in (("conversationId", "Conversation"), ("traceId", "ReasoningTrace")):
                if field in p and (source, p[field]) not in self.nodes:
                    del p[field]
        for field, kinds in (("sourceMsgIds", ("Message",)), ("sourceObsIds", ("Observation",)),
                             ("sourceIds", ("Observation", "Reflection"))):
            ids = {i for p in claims for i in p.get(field, ())}
            found = {i for i in ids if any((kind, i) in self.nodes or (kind, i) in nodes for kind in kinds)}
            if field != "sourceMsgIds":
                for kind in kinds:
                    for chunk in batches(ids - found):
                        visible = S.workspace()
                        query = S.source_ids(kind, visible)
                        found.update(r["id"] for r in await self.memory._read(query, {**visible.params, "ids": chunk}))
            for p in claims:
                if field in p:
                    p[field] = [i for i in p[field] if i in found]

    def _link(self, row: dict, label: str, targets, incoming: bool) -> dict | None:
        if not set(row["targetLabels"]) <= LABELS.keys():
            return None
        target = Q.primary_label(row["targetLabels"]), row["target"]
        if target not in targets:
            return None
        source = label, row["source"]
        if incoming:
            source, target = target, source
        kind = row["type"]
        entity = source[0] == target[0] == "Entity"
        if kind not in RELATIONSHIPS and not (entity and kind in self.memory.config.long_term.allowed_relations):
            return None
        allowed = RELATIONSHIPS.get(kind, RELATIONSHIPS["RELATED_TO"])
        props = {k: v for k, v in row["props"].items() if k in allowed}
        if "sourceMessages" in props:
            props["sourceMessages"] = [i for i in props["sourceMessages"] if ("Message", i) in self.nodes]
        return dict(t="rel", sourceLabel=source[0], targetLabel=target[0],
                   source=source[1], target=target[1], type=kind, props=props)

    async def _links(self, selected, targets, *, incoming=False, emit=False):
        """Return only internal links. The selected end is the index seek in either direction."""
        sources = defaultdict(list)
        for label, key in selected:
            sources[label].append(key)
        other = list(dict.fromkeys(i for _, i in targets))
        for label in S.ORDER:
            for keys in batches(sources[label]):
                spaces = []
                if emit and label in ("Entity", *S.TEAM):
                    held = {self.nodes[label, i]["props"]["space"] for i in keys}
                    spaces = [s for s in self.header["spaces"] if s in held]
                for chunk in batches(other):
                    query = S.links(label, incoming=incoming, emit=emit)
                    params = {"keys": keys, "targets": chunk, "spaces": spaces, "wire": self.wire,
                              "skip": 0, "limit": S.PAGE}
                    while rows := await self.memory._read(query, params):
                        for row in rows:
                            if link := self._link(row, label, targets, incoming):
                                yield link
                        if len(rows) < S.PAGE:
                            break
                        params["skip"] += len(rows)

    async def _closure(self, root: tuple, node: dict, *, items: int | None, size: int | None) -> tuple[dict, int] | None:
        """Follow group_link in the store. Do not prefetch an unbounded fan-out to learn it won't fit."""
        group = {} if root in self.nodes else {root: node}
        cost = _charge(node) if size is not None else 0
        if size is not None and cost > size:
            return None
        stack = [root]
        while stack:
            label, key = stack.pop()
            for incoming in (False, True):
                if not incoming and label not in ("Skill", "SkillVersion", "Entity"):
                    continue
                visible = S.workspace()
                query = S.group(label, visible, incoming=incoming)
                skip = 0
                while True:
                    limit = min(S.PAGE, items - len(group) + 1) if items is not None else S.PAGE
                    params = {**visible.params, "ids": [key], "skip": skip, "limit": limit}
                    rows = await self.memory._read(query, params)
                    page = dict(_node(row) for row in rows)
                    await self._sources(page)
                    for child, part in page.items():
                        if child in group or child in self.nodes:
                            continue
                        if items is not None and len(group) >= items:
                            return None
                        if size is not None:
                            cost += _charge(part)
                            if cost > size:
                                return None
                        group[child] = part
                        stack.append(child)
                    if len(rows) < limit:
                        break
                    skip += len(rows)
        if size is not None:
            # Each newly internal relationship once, including loops and parallel edges.
            for incoming, endpoints in ((False, self.taken.union(group)), (True, self.taken)):
                async for link in self._links(group, endpoints, incoming=incoming):
                    cost += len(encoded(link))
                    if cost > size:
                        return None
        return group, cost

    async def _ranked(self, tier: tuple, cursor: dict, limit: int) -> list[dict]:
        visible = S.workspace()
        query = S.ranked(tier, visible, mentions=bool(self.personal), after=bool(cursor))
        params = {**visible.params, "agent": self.header["agent"], "epoch": datetime(1970, 1, 1, tzinfo=UTC),
                  "limit": limit, "wire": self.wire, **cursor}
        if not self.personal:
            return await self.memory._read(query, params)
        # Merge the top page for each chunk. A mentioned id sorts ahead of
        # its unmentioned copies. Already accepted keys are skipped below.
        page = []
        for runs in batches(self.personal):
            for personal in batches(self.personal if tier != S.TIERS[0] else runs):
                rows = await self.memory._read(query, {**params, "runs": runs, "personal": personal})
                if len(runs) == len(self.personal):
                    return rows
                by_key = {(r["kind"], r["key"]): r for r in rows + page}
                for r in rows:
                    if r["boost"]:
                        by_key[r["kind"], r["key"]] = r
                page = sorted(by_key.values(), key=lambda r: (-r["boost"], -r["score"], -r["stamp"].timestamp(),
                                                              r["kind"], r["key"]))[:limit]
        return page

    async def _budget(self, budget: SliceBudget) -> None:
        for tier in S.TIERS:
            cursor = {}
            while len(self.taken) < budget.max_items and self.size < budget.max_bytes:
                limit = min(S.PAGE, budget.max_items - len(self.taken))
                rows = await self._ranked(tier, cursor, limit)
                page = dict(_node(row) for row in rows)
                await self._sources(page)
                for (key, node), row in zip(page.items(), rows):
                    if key in self.taken:
                        continue
                    remaining = budget.max_bytes - self.size
                    items = budget.max_items - len(self.taken)
                    if not items or not remaining:
                        return
                    if row["linked"]:
                        result = await self._closure(key, node, items=items, size=remaining)
                        if result is None:
                            return
                        group, cost = result
                    else:
                        group, cost = {key: node}, _charge(node)
                        if cost > remaining:
                            return
                    self.nodes.update(group)
                    self.taken.update(group)
                    self.size += cost
                if len(rows) < limit:
                    break
                cursor = {field: rows[-1][field] for field in ("boost", "score", "stamp", "kind", "key")}

    async def _include(self, key: tuple, node: dict) -> None:
        if key in self.taken:
            return
        await self._sources({key: node})
        group, _ = await self._closure(key, node, items=None, size=None)
        self.nodes.update(group)

    async def _pins(self, pins: tuple) -> list[dict]:
        if not pins:
            return []
        wanted = set(pins)
        found = set()
        for key, node in list(self.nodes.items()):
            matched = wanted.intersection((key[1], node["props"].get("identifier")))
            if matched:
                found.update(matched)
                await self._include(key, node)
        for chunk in batches(pins):
            for label in S.PIN_LABELS:
                for field in (("id", "identifier") if label in v2.MEMORY_LABELS else ("id",)):
                    visible = S.workspace()
                    query = S.pin(label, field, visible)
                    for row in await self.memory._read(query, {**visible.params, "ids": chunk}):
                        key, node = _node(row)
                        found.update(wanted.intersection((key[1], node["props"].get("identifier"))))
                        await self._include(key, node)
        missing = wanted - found
        redirects = []
        for chunk in batches(i for i in pins if i in missing):
            for spaces in batches(["org:", *self.personal]):
                for field in ("id", "identifier"):
                    for row in await self.memory._read(S.forwarding(field), {"ids": chunk, "spaces": spaces}):
                        matches = missing.intersection((row["key"], row["identifier"]))
                        if not matches:
                            continue
                        survivor = await self._survivor(row)
                        if survivor:
                            for pin in sorted(matches):
                                redirects.append(dict(t="redirect", id=pin, identifier=row["identifier"], survivor=survivor))
                                missing.remove(pin)
        return redirects + [dict(t="withdrawn", id=i) for i in pins if i in missing]

    async def _survivor(self, member: dict) -> str | None:
        """Only follow exact ids in the space in which the member was authorized."""
        space, key = member["space"], member["survivor"]
        seen = {member["key"]}
        while key not in seen:
            seen.add(key)
            rows = await self.memory._read(S.forwarding("id"), {"ids": [key], "spaces": [space]})
            if not rows:
                target = self.nodes.get(("Entity", key))
                if target is None and space == "org:":
                    visible = S.workspace()
                    query = S.pin("Entity", "id", visible)
                    rows = await self.memory._read(query, {**visible.params, "ids": [key]})
                    if rows:
                        _, target = _node(rows[0])
                if target and target["props"]["space"] == space:
                    await self._include(("Entity", key), target)
                    return key
                break
            key = rows[0]["survivor"]
        return None

    async def select(self, *, agent_metadata: bool, pins: tuple, budget: SliceBudget) -> list[dict | bytes]:
        await self._outside(agent_metadata)
        await self._budget(budget)
        self.header.update(budgetedNodes=len(self.taken), budgetedBytes=self.size)
        exceptions = await self._pins(pins)
        records: list[dict | bytes] = []
        # These vectors are graph analysis results, independent of the text
        # embedder. Record only widths present in the authorized transfer.
        widths = {}
        for key in sorted(self.taken) + sorted(self.nodes.keys() - self.taken):
            row = self.nodes[key]
            for name in GRAPH_VECTORS.intersection(row["props"]):
                width = len(row["props"][name])
                require(0 < width <= 512 and widths.setdefault(name, width) == width,
                        "inconsistent graph embedding dimensions")
            records.append(row["line"] if key in self.taken else row)
        if widths:
            self.header["graphDimensions"] = widths
        async for link in self._links(self.nodes, self.nodes, emit=True):
            records.append(link)
        records.extend(exceptions)
        return records


def remote_budget(limits: SlicesConfig, requested: SliceBudget | None) -> SliceBudget:
    """A remote caller may lower either workspace limit independently."""
    if requested is None:
        return SliceBudget(limits.max_items, limits.max_bytes)
    return SliceBudget(min(requested.max_items, limits.max_items), min(requested.max_bytes, limits.max_bytes))


async def export(memory: Memory, context: SessionContext, *, users: Sequence[str], budget: SliceBudget | None,
                 pinned: Sequence[str], personal_vectors: bool, path: Path, programmatic: bool = False) -> SliceInfo:
    if memory.config.local.enabled:
        raise LocalStoreError("a local cache cannot export server slices")
    named = exact_ids(users, "users", string)
    pins = exact_ids(pinned, "pinned", pin_id)
    # Validate the request before any store access. A session checks its
    # identity before grants, while a program must authorize the supplied key first.
    if not programmatic:
        await _check_agents(memory.store, context.agent_id)
    teams = _authorize(context, named, programmatic=programmatic)
    if programmatic:
        await _check_agents(memory.store, context.agent_id)
    if type(personal_vectors) is not bool:
        raise TypeError("personal_vectors must be a boolean")
    cfg = memory.config.slices
    if budget is None:
        budget = SliceBudget(cfg.max_items, cfg.max_bytes)
    if not isinstance(budget, SliceBudget):
        raise TypeError("budget must be a SliceBudget")
    meta = await transfer_schema(memory.store)
    require(memory.origin, "setup is required before export")
    if named:
        memory._writable()
        if is_read_only(memory.store):
            raise ReadOnlyError("exporting named users requires a writable store")
        if not callable(getattr(memory.store, "write_guarded", None)):
            raise StoreError("exporting named users requires a store that implements or delegates write_guarded")
    # Selection spans several reads. Serialize transactional deletion, and let
    # the batch eraser signal even a job that starts and ends during selection.
    async with memory._flush_lock(), memory._forget.flush():
        return await _export(memory, context, named, teams, pins, budget, personal_vectors, path, meta.properties())


async def _export(memory: Memory, context: SessionContext, named: tuple[str, ...], teams: set[str],
                  pins: tuple[str, ...], budget: SliceBudget, personal_vectors: bool, path: Path, meta: dict) -> SliceInfo:
    versions = []
    for chunk in batches(named):
        jobs = await forgetting.job_versions(memory, set(chunk))
        if jobs is None:
            raise VisibilityError("cannot export a user while erasure is pending")
        versions.append(jobs)
    if "team:*" in teams:
        teams.remove("team:*")
        for label in S.TEAM_LABELS:
            teams.update(r["space"] for r in await memory._read(distinct_spaces(label), {"prefix": "team:"}))
    now = memory._now()
    header = dict(format=FORMAT, version=VERSION, meta=meta,
                  origin=memory.origin, sliceId="sl-" + keys.new_id(), agent=context.agent_id,
                  users=list(named), spaces=["org:", "agent:" + context.agent_id, *sorted(teams),
                                             *("user:" + u for u in named)],
                  issuedAt=now, expiresAt=now + timedelta(days=memory.config.slices.ttl_days), complete=True,
                  personalVectors=personal_vectors, budget=dict(max_items=budget.max_items, max_bytes=budget.max_bytes))
    selection = _Selection(memory, header)
    records = await selection.select(agent_metadata=_agent_wide(context), pins=pins, budget=budget)
    ledger = await _deletions(memory, header)
    prior = {r["id"]: r["erasedAt"] for jobs in versions for r in jobs if r["erasedAt"] is not None}
    if (any(memory._forget.interrupted(user) for user in named)
            or prior != {erasure_id(r["user"]): r["at"] for r in ledger if r["t"] == "erasure"}):
        raise VisibilityError("user erasure overlapped export")
    records.extend(ledger)
    if not named:
        return await file_call(write, path, header, records)
    # Establish ownership on the worker before returning the path. Even a
    # cancelled stage leaves the caller able to clean up its private file.
    files = ExitStack()
    try:
        temp, result = await file_call(files.enter_context, staged(path, header, records))
        await _publish(memory, versions, result, temp, path)
    except BaseException as error:
        try:
            await file_call(files.close)
        except BaseException as cleanup:
            error.add_note(f"Private file cleanup also failed with {type(cleanup).__name__}.")
        raise
    await file_call(files.close)
    return result


async def _publish(memory: Memory, versions: list[list[dict]], result: SliceInfo, temp: Path, path: Path) -> None:
    """Commit the guard before the one non-replayable operation, then release only our token."""
    if any(memory._forget.interrupted(user) for user in result.users):
        raise VisibilityError("user erasure overlapped export")
    token = result.slice_id
    guards: list[forgetting.Op] = [(S.GUARD_ORIGIN, {"origin": result.origin})]
    guards.extend((forgetting.GUARD_JOBS, {"jobs": chunk}) for chunk in versions)
    params = [{"jobs": chunk, "token": token} for chunk in versions]
    registration = asyncio.create_task(write_guarded(
        memory.store, guards, [(S.MARK, p) for p in params], reasons=("erased",)))
    failure = None
    try:
        await finish(registration)
        await file_call(os.replace, temp, path)
    except GuardRefused as refusal:
        raise VisibilityError("user erasure or origin change overlapped export") from refusal
    except BaseException as error:
        failure = error
        error.add_note(f"Slice {token} publication interrupted. Inspect the destination and publication markers.")
        raise
    finally:
        # Cancellation can arrive after commit but before finish returns.
        # A failed or ambiguous commit must never be followed by a replace.
        if not registration.cancelled() and registration.exception() is None:
            try:
                await finish(asyncio.create_task(memory.store.write_batch([(S.RELEASE, p) for p in params])))
            except BaseException as error:
                if failure is None:
                    error.add_note(f"Slice {token} published. Check publication markers before retrying.")
                    raise
                failure.add_note(f"Release of slice {token} also failed with {type(error).__name__}.")
