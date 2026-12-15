"""Select the allowed graph first, then budget complete workspace items."""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory._scope_filter import SpaceFilter
from neo4j_agent_memory._slice_format import (
    FORMAT, GRAPH_VECTORS, RESERVED, VERSION, closure, encoded, exact_ids, group_link, pin_id, require,
    string, write,
)
from neo4j_agent_memory.errors import LocalStoreError, ScopeError, VisibilityError
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.manager import transfer_schema
from neo4j_agent_memory.slices import SliceBudget, SliceInfo
from neo4j_agent_memory.schema.slices import LABELS, RELATIONSHIPS
from neo4j_agent_memory.spaces import _agent_wide, _check_agents, check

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


async def _deletions(memory: Memory, header: dict) -> list[dict]:
    # One extra day covers skew at the boundary of the server's retention window.
    at = header["issuedAt"]
    since = at - timedelta(days=memory.config.slices.ttl_days + 1)
    records = [dict(t="tombstone", identifier=t.identifier, rev=t.rev, origin=t.origin, reason=t.reason,
                    at=t.forgotten_at)
               async for t in forgetting.tombstones(memory, spaces=header["spaces"], since=since)
               if t.forgotten_at <= at]
    rows = await memory._read(
        "MATCH (w:Withdrawal) WHERE w.space IN $spaces AND w.withdrawnAt > $since AND w.withdrawnAt <= $at "
        "RETURN w.identifier AS identifier, w.rev AS rev, w.origin AS origin, w.space AS space, w.withdrawnAt AS at",
        {"spaces": [s for s in header["spaces"] if s.startswith(("org:", "team:"))], "since": since, "at": at})
    records.extend(dict(t="withdrawal", **r) for r in rows)
    records.extend(dict(t="erasure", **r) for r in await forgetting.erasure_evidence(memory, header["users"]))
    return records


class _Selection:
    def __init__(self, memory: Memory, header: dict):
        self.memory = memory
        self.header = header
        self.nodes = {}
        self.links = []
        self.parts = defaultdict(set)
        self.mentioned = set()
        self.merged = {}

    def _add(self, row: dict) -> None:
        labels = sorted(row["labels"])
        label = Q.primary_label(labels)
        props = row["props"]
        if set(labels) - LABELS.keys():
            return
        if "mergedInto" in props:
            # The complete member and its source links stay on the server.
            # Only an exact pin on a readable entity can use its forwarding id.
            if label == "Entity":
                self.merged[props["id"]] = (props["identifier"], props["space"], props["mergedInto"])
            return
        if label == "Statement" and props["space"] == "org:" and not props.get("curated"):
            return
        if label == "Skill" and props.get("status") != "published":
            return
        if label in ("Reflection", "Observation") and props.get("supersededById"):
            return
        if props.get("space", "").startswith("user:") and not self.header["personalVectors"]:
            props = {k: v for k, v in props.items() if not k.lower().endswith("embedding")}
        allowed = set().union(*(LABELS[name] for name in labels)) - RESERVED
        props = {k: v for k, v in props.items() if k in allowed}
        if label in v2.MEMORY_LABELS:
            props.setdefault("parentRevs", [])
        key = props[Q.snapshot_key(label)]
        self.nodes[label, key] = dict(t="node", labels=labels, key=key, props=props)

    async def select(self, *, agent_metadata: bool) -> None:
        users = self.header["users"]
        agent = self.header["agent"]
        spaces = tuple(self.header["spaces"])
        personal = tuple("user:" + u for u in users)
        broad = tuple(s for s in spaces if not s.startswith("user:"))
        targets = {"Conversation": personal, "Message": personal, "AgentStep": personal,
                   "ReasoningTrace": personal, "ToolCall": personal, "Statement": spaces,
                   "Entity": ("org:", *personal), "Observation": broad, "Reflection": broad,
                   "Skill": broad, "Community": personal + ("agent:" + agent,), "EntityPath": personal}
        visible = SpaceFilter(targets, tuple(users), set(), None)
        for label, allowed in targets.items():
            if not allowed:
                continue
            condition = visible.visible("n", label)
            if label in ("Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall"):
                condition += " AND n.agentId=$agent"
            if label == "Statement":
                condition += " AND n.mergedInto IS NULL"
            for row in await self.memory._read(
                    f"MATCH (n:{label}) WHERE {condition} RETURN labels(n) AS labels, properties(n) AS props",
                    {**visible.params, "agent": agent}):
                self._add(row)

        if agent_metadata:
            for clause in (
                "MATCH (n:Agent {id:$agent})",
                "MATCH (a:Agent {id:$agent})-[:HAS_CRITERIA]->(n:CriteriaRevision) WHERE n.revision=a.criteriaRevision",
                "MATCH (:Agent {id:$agent})-[:USES_ONTOLOGY]->(n:OntologyRevision)",
                "MATCH (o:Ontology {workspaceDefault:true})-[:HAS_REVISION]->(n:OntologyRevision) "
                "WITH n ORDER BY n.revision DESC LIMIT 1",
            ):
                await self._expand(clause, {"agent": agent})
            await self._expand_ids("OntologyRevision", "MATCH (n:Ontology)-[:HAS_REVISION]->(:OntologyRevision {id:id})")
        for source_label, clause in (
            ("Skill", "MATCH (s:Skill {id:id})-[:HAS_VERSION]->(n:SkillVersion) WHERE n.id=s.publishedVersionId"),
            ("SkillVersion", "MATCH (:SkillVersion {id:id})-[:HAS_STEP|HAS_COMPONENT]->(n)"),
            ("ToolCall", "MATCH (:ToolCall {id:id})-[:INSTANCE_OF]->(n:Tool)"),
            ("Entity", "MATCH (:Entity {id:id})<-[:ALIAS_OF]-(n:Alias)"),
        ):
            await self._expand_ids(source_label, clause)

        self._sources()
        await self._links()

    async def _expand(self, clause: str, params: dict) -> None:
        for row in await self.memory._read(clause + " RETURN labels(n) AS labels, properties(n) AS props", params):
            self._add(row)

    async def _expand_ids(self, label: str, clause: str) -> None:
        ids = [key for source_label, key in self.nodes if source_label == label]
        if ids:
            await self._expand("UNWIND $ids AS id " + clause, {"ids": ids})

    def _sources(self) -> None:
        """Keep a shared claim readable without disclosing its private source ids."""
        for (label, _), node in self.nodes.items():
            if label not in ("Statement", "Observation", "Reflection"):
                continue
            props = node["props"]
            for field, source in (("conversationId", "Conversation"), ("traceId", "ReasoningTrace")):
                if field in props and (source, props[field]) not in self.nodes:
                    del props[field]
            for field, sources in (("sourceMsgIds", ("Message",)), ("sourceObsIds", ("Observation",)),
                                   ("sourceIds", ("Observation", "Reflection"))):
                if field in props:
                    props[field] = [i for i in props[field] if any((kind, i) in self.nodes for kind in sources)]

    async def _links(self) -> None:
        selected = defaultdict(list)
        for label, key in self.nodes:
            selected[label].append(key)
        for source_label, ids in selected.items():
            for row in await self.memory._read(Q.snapshot_relationships_read(source_label), {"keys": ids}):
                if not set(row["targetLabels"]) <= LABELS.keys():
                    continue
                target_label = Q.primary_label(row.pop("targetLabels"))
                source, target = (source_label, row["source"]), (target_label, row["target"])
                if target not in self.nodes:
                    continue
                kind = row["type"]
                # Ranking must not disclose a mention in a different user's
                # run. Only the agent's selected messages reach this point.
                if kind == "MENTIONS" and source_label == "Message" and target_label == "Entity":
                    self.mentioned.add(row["target"])
                entity_relation = source_label == target_label == "Entity"
                if kind not in RELATIONSHIPS and not (entity_relation and kind in self.memory.config.long_term.allowed_relations):
                    continue
                props = row["props"]
                if "sourceMessages" in props:
                    props["sourceMessages"] = [i for i in props["sourceMessages"] if ("Message", i) in self.nodes]
                allowed = RELATIONSHIPS.get(kind, RELATIONSHIPS["RELATED_TO"])
                row["props"] = {k: v for k, v in props.items() if k in allowed}
                self.links.append((source, target, dict(t="rel", sourceLabel=source_label, targetLabel=target_label, **row)))
                group_link(self.parts, self.nodes, source, target, kind)

    def _rank(self, key: tuple) -> tuple:
        label, i = key
        p = self.nodes[key]["props"]
        at = p.get("updatedAt") or p.get("saidAt") or p.get("createdAt")
        tier = {"Entity": 0, "Statement": 1, "Observation": 1, "Reflection": 1, "Skill": 2}[label]
        return (tier, i not in self.mentioned, -p.get("salience", p.get("mentionCount", 0)),
                -at.timestamp() if at else 0, key)

    def _redirects(self, missing: set[str]) -> list[dict]:
        """Resolve a requested id only through a complete, readable same-space chain."""
        redirects = []
        for key, (identifier, space, survivor) in self.merged.items():
            wanted = missing.intersection((key, identifier))
            if not wanted:
                continue
            seen = {key}
            while survivor not in seen and survivor in self.merged and self.merged[survivor][1] == space:
                seen.add(survivor)
                survivor = self.merged[survivor][2]
            target = self.nodes.get(("Entity", survivor))
            if target and target["props"]["space"] == space:
                for pin in sorted(wanted):
                    redirects.append(dict(t="redirect", id=pin, identifier=identifier, survivor=survivor))
                    missing.remove(pin)
        return redirects

    def records(self, pinned: tuple[str, ...], budget: SliceBudget) -> list[dict]:
        """Charge each complete org group once, including newly internal edges."""
        org = {k for k, row in self.nodes.items() if row["props"].get("space") == "org:"}
        roots = {k for k in org if k[0] in ("Entity", "Statement", "Observation", "Reflection", "Skill")}
        adjacent = defaultdict(list)
        for source, target, r in self.links:
            adjacent[source].append((target, r))
            if source != target:
                adjacent[target].append((source, r))
        taken = set()
        size = 0
        for key in sorted(roots, key=self._rank):
            if key in taken:
                continue
            group = closure(self.parts, {key}) - taken
            if len(taken) + len(group) > budget.max_items:
                break
            extra = sum(len(encoded(self.nodes[k])) for k in group)
            extra += sum(len(encoded(r)) for k in group for other, r in adjacent[k]
                         if other in taken or (other in group and k <= other))
            if size + extra > budget.max_bytes:
                break
            taken.update(group)
            size += extra
        self.header["budgetedNodes"] = len(taken)
        self.header["budgetedBytes"] = size
        included = set(self.nodes) - org
        # Child records with no independent space follow the selected parent.
        for root in roots:
            included.difference_update(self.parts[root] - org)
        included.update(taken)
        found = set()
        wanted = set(pinned)
        for k, r in self.nodes.items():
            matched = wanted.intersection((k[1], r["props"].get("identifier")))
            if matched:
                found.update(matched)
                included.update(closure(self.parts, {k}))
        missing = wanted - found
        redirects = self._redirects(missing)
        for redirect in redirects:
            included.update(closure(self.parts, {("Entity", redirect["survivor"])}))
        records = [self.nodes[k] for k in sorted(taken)] + [self.nodes[k] for k in sorted(included - taken)]
        # These vectors are graph analysis results, independent of the text
        # embedder. Record only widths present in the authorized transfer.
        widths = {}
        for row in records:
            for name in GRAPH_VECTORS.intersection(row["props"]):
                width = len(row["props"][name])
                require(0 < width <= 512 and widths.setdefault(name, width) == width,
                        "inconsistent graph embedding dimensions")
        if widths:
            self.header["graphDimensions"] = widths
        records += [r for a, b, r in self.links if a in included and b in included]
        records += redirects
        records += [dict(t="withdrawn", id=i) for i in pinned if i in missing]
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
    # Selection spans several reads. Serialize transactional deletion, and let
    # the batch eraser signal even a job that starts and ends during selection.
    async with memory._flush_lock(), memory._forget.flush():
        return await _export(memory, context, named, teams, pins, budget, personal_vectors, path, meta.properties())


async def _export(memory: Memory, context: SessionContext, named: tuple[str, ...], teams: set[str],
                  pins: tuple[str, ...], budget: SliceBudget, personal_vectors: bool, path: Path, meta: dict) -> SliceInfo:
    if "team:*" in teams:
        teams.remove("team:*")
        teams.update(r["space"] for r in await memory._read(
            "MATCH (n) WHERE n.space STARTS WITH 'team:' RETURN DISTINCT n.space AS space", {}))
    if set(named) & await memory._forget.excluded_users():
        raise VisibilityError("cannot export a user while erasure is pending")
    prior = await forgetting.erasures(memory, named)
    now = memory._now()
    header = dict(format=FORMAT, version=VERSION, meta=meta,
                  origin=memory.origin, sliceId="sl-" + keys.new_id(), agent=context.agent_id,
                  users=list(named), spaces=["org:", "agent:" + context.agent_id, *sorted(teams),
                                             *("user:" + u for u in named)],
                  issuedAt=now, expiresAt=now + timedelta(days=memory.config.slices.ttl_days), complete=True,
                  personalVectors=personal_vectors, budget=dict(max_items=budget.max_items, max_bytes=budget.max_bytes))
    selection = _Selection(memory, header)
    await selection.select(agent_metadata=_agent_wide(context))
    ledger = await _deletions(memory, header)
    if (set(named) & await memory._forget.excluded_users()
            or prior != {r["user"]: r["at"] for r in ledger if r["t"] == "erasure"}):
        raise VisibilityError("user erasure overlapped export")
    records = selection.records(pins, budget) + ledger
    return write(path, header, records)
