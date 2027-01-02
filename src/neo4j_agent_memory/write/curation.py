"""Compare agent memories across spaces. Only this stage can create a proposal.

Evidence is read through the sources, never inferred from the number of votes
or the number of copies. The queue keeps counts, never transcript text.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Collection, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._batching import read_group
from neo4j_agent_memory._verdict_read import outcomes
from neo4j_agent_memory.errors import ConfigError, ConflictError, HookError, StaleError
from neo4j_agent_memory.forgetting import job_versions
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GuardRefused
from neo4j_agent_memory.write.analyse import fingerprint
from neo4j_agent_memory.write.curation_candidates import (
    catalogue, comparable, comparison_fields, dependencies, equivalence, expand_groups, group_key,
    load_statements, pending_for, prepare_summary, same_claim, selected, summaries_for, wordings_differ,
)
from neo4j_agent_memory.write.curation_cursor import Cursor
from neo4j_agent_memory.write.curation_eligibility import (
    admitted, commit, owner_index, owners_for, reviewed_summary, support, support_users,
)
from neo4j_agent_memory.write.curation_publication import PromotionRefused, move
from neo4j_agent_memory.write.curation_queries import LABELS, REVIEW_CHARGE, proposal_write, quota_id
from neo4j_agent_memory.write.llm import UserForgotten
from neo4j_agent_memory.write.reconcile_candidates import Item, Lane, Pair
from neo4j_agent_memory.write.stage_run import StageRun

if TYPE_CHECKING:
    from neo4j_agent_memory.config import CurationConfig
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.models import StageReport
    from neo4j_agent_memory.write.flush_budget import FlushBudget


# Counts are capped independently. An adverse verdict never subtracts corroboration.
COUNTS = (("agents", 0.35, 3), ("users", 0.25, 3), ("runs", 0.20, 5))
VERDICT_WEIGHT = 0.20

# A claim with one of these could not be compared or scored in full.
CLAIM_BLOCKS = ("structured_fact", "about", "sources")
# Every reason a proposal can be held back from automatic promotion.
BLOCK_CODES = (*CLAIM_BLOCKS, "wording", "agents", "users", "trusted", "contradicts_curated", "daily_cap")


def score(inputs: dict) -> float:
    base = sum(weight * min(inputs[key] / limit, 1) for key, weight, limit in COUNTS)
    return base + VERDICT_WEIGHT * max(inputs["verdict_balance"], 0)


def _inputs(items: Sequence[dict], verdicts: dict[str, str | None]) -> dict:
    """Only a message from a conversation establishes the user behind an item."""
    agents = set()
    users = set()
    runs = set()
    trusted = True
    support = []
    for item in items:
        agent = item.get("promotedFrom") or item.get("agentId")
        if agent:
            agents.add(agent)
        own = set()
        if not item.get("sources"):
            trusted = False
        for source in item.get("sources", ()):
            if source["role"] not in ("user", "assistant") or source["agent"] != agent:
                trusted = False
            if source["user"]:
                users.add(source["user"])
            own.add(source["run"])
        runs.update(own)
        support.append({"id": item["id"], "agent_id": agent, "runs": len(own),
                        "verdicts": dict(Counter(verdicts.get(cid) or "none" for cid in own))})
    balance = sum((verdicts.get(cid) == "success") - (verdicts.get(cid) == "failure") for cid in runs)
    return {"agents": len(agents), "agent_ids": sorted(agents), "users": len(users), "runs": len(runs),
            "verdict_balance": balance / len(runs) if runs else 0.0, "trusted": int(trusted),
            "contradicts_curated": 0, "support": support, "blocked": []}


async def _evidence(memory: Memory, items: dict[str, dict], *, excluding_runs: Sequence[str] = (),
                    excluding_message: str | None = None, hidden: set[str] | None = None,
                    known_runs: Collection[str] = ()) -> dict:
    """Collect all eligible sources and return only verdicts missing from this pass."""
    peers = bool(excluding_runs or excluding_message)
    rows = await memory._read(Q.ERASE_SUPPORT_MESSAGES[peers], {"ids": list(items)})
    affected = set()
    runs = set()
    for row in rows:
        if row["run"] in excluding_runs or row["message"] == excluding_message:
            affected.add(row["id"])
            continue
        items[row["id"]].setdefault("sources", []).append(row)
        if hidden and row["user"] in hidden:
            # Preserve grouping so the surviving subset cannot independently
            # promote this item. Do not retrieve the user's verdicts.
            items[row["id"]]["_hidden"] = True
            continue
        # A prior lookup counts even when the run had no effective verdict.
        if row["run"] not in known_runs:
            runs.add(row["run"])
    for item_id in affected:
        if not items[item_id].get("sources"):
            del items[item_id]
    return await outcomes(memory, sorted(runs))


async def recount(memory: Memory, support_ids: Sequence[str], *, excluding_runs: Sequence[str] = (),
                  excluding_message: str | None = None, proposal: dict | None = None) -> tuple[list[str], dict]:
    """Rebuild the support totals after erasure, including surviving merged members."""
    items = {}
    for label, query in Q.ERASE_SUPPORT_ITEMS.items():
        rows = await memory._read(query, {"ids": list(support_ids)})
        items.update((row["id"], row) for row in rows
                     if label == "Statement" or row["conversationId"] not in excluding_runs)
    verdicts = await _evidence(memory, items, excluding_runs=excluding_runs, excluding_message=excluding_message)
    ids = [i for i in support_ids if i in items]
    inputs = _inputs([items[i] for i in ids], verdicts)
    if proposal and proposal["status"] in ("proposed", "rejected"):
        # An erasure changes corroboration. It does not reconcile the
        # remaining claim against the workspace or resolve a contradiction.
        inputs["contradicts_curated"] = int(bool(proposal.get("supersedesId")))
        previous = json.loads(proposal["inputs"]).get("blocked", ())
        inputs["blocked"] = [b for b in previous if b in CLAIM_BLOCKS]
        if wordings_differ([items[i] for i in ids]):
            inputs["blocked"].append("wording")
        _support_blocks(inputs)
        if "daily_cap" in previous and not inputs["blocked"]:
            inputs["blocked"].append("daily_cap")
    return ids, inputs


async def _today(memory: Memory, agents: Sequence[str], *, review_time: datetime | None = None) -> Counter:
    """Only committed admissions or automatic moves spend their respective allowances."""
    now = review_time or memory._now()
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (q:PipelineMeta {id:id.key, workspaceId:''}) "
        "RETURN id.agent AS agent, q.used AS used",
        {"ids": [dict(key=quota_id(now, a, review=review_time is not None), agent=a) for a in agents]})
    return Counter({row["agent"]: row["used"] for row in rows})


def _support_blocks(inputs: dict) -> None:
    blocked = inputs["blocked"]
    for key in ("agents", "users"):
        if inputs[key] < 2:
            blocked.append(key)
    if not inputs["trusted"]:
        blocked.append("trusted")
    if inputs["contradicts_curated"]:
        blocked.append("contradicts_curated")


def _band(items: Sequence[dict], inputs: dict, value: float, config: CurationConfig, spent: Counter) -> str | None:
    item = items[0]
    blocked = inputs["blocked"]
    if not equivalence(item):
        blocked.append("structured_fact")
    elif not item["entities"] or not item.get("sources"):
        blocked.append("about" if not item["entities"] else "sources")
    if wordings_differ(items):
        blocked.append("wording")
    elif not blocked and value < config.review_at:
        return None
    _support_blocks(inputs)
    if value >= config.promote_at and not blocked:
        if all(spent[agent] < config.max_auto_per_agent_per_day for agent in inputs["agent_ids"]):
            return "promote"
        blocked.append("daily_cap")
    return "review"


async def _targets(run: StageRun, items: Sequence[dict], curated: Sequence[dict]) -> tuple[str | None, str | None, bool]:
    """Ask reconciliation for its decisions, without writing links or closing any fact."""
    from neo4j_agent_memory.write.reconcile import ReconcileStage

    key = equivalence(items[0])
    if key is None or not items[0]["entities"]:
        return None, None, False
    pairs = []
    compared = []
    target = contrary = None
    close = False
    for other in curated:
        other_key = equivalence(other)
        if key == other_key:
            target = other["id"]
            compared.append(other)
        elif same_claim(key, other_key):
            contrary = other["id"]
            close = True  # reconciliation closes a direct denial by rule
            compared.append(other)
        else:
            for item in items:
                if Item(item).slot()[:2] == Item(other).slot()[:2]:
                    pairs.append(Pair(Item(item), Item(other), Lane("slot")))
                    compared.append(other)
    # Dropping a hidden contradiction would make an automatic promotion
    # appear safe. Skip the comparison and the proposal together instead.
    if not compared:
        return None, None, False
    group = support([*items, *compared])
    users = await owners_for(run.memory, group)
    if users is None or (users and await job_versions(run.memory, users) is None):
        raise UserForgotten("curation")
    if not contrary and pairs and run.memory.config.reconcile.enabled:
        stage = ReconcileStage(run.memory)
        inner = StageRun(run.memory, stage, run.semaphore, budget=run.budget)

        def interrupted() -> bool:
            # The judge may queue several calls or retry an earlier one.
            if any(run.memory._forget.interrupted(user) for user in users):
                raise UserForgotten("curation")
            return False

        try:
            with inner.user_work(min(users), abandoned=interrupted) if users else nullcontext():
                decisions = await stage._decide(inner, pairs)
        finally:
            run.absorb(inner)
        if not await admitted(run.memory, group):
            raise UserForgotten("curation")
        if decisions:
            decision = decisions[0]
            contrary = decision.pair.candidate.id
            close = decision.closed and decision.pair.ordered[0].id == contrary
    return target, contrary, close


async def team_proposals(memory: Memory, items: Sequence[dict]) -> list[dict]:
    """Match team items to workspace facts. The human decision has no numeric score."""
    candidates = await load_statements(memory, "Team", [i["id"] for i in items if i["label"] == "Statement"])
    curated = await comparable(memory, candidates)
    run = StageRun(memory, _Stage(), asyncio.Semaphore(1))
    proposals = []
    owners = {}
    for item in items:
        proposal = dict(id=keys.new_id(), kind=item["itemKind"], itemId=item["id"], inputs="{}",
                        supportIds=[item["id"]], supportRevs=[item["rev"]], targetSpace="org:",
                        agentId=item.get("promotedFrom"), stage="curation", createdAt=memory._now(),
                        status="proposed")
        if not await admitted(memory, proposal):
            raise StaleError("team item is no longer available")
        if item["label"] == "Statement":
            candidate = candidates.get(item["id"])
            if not candidate:
                raise ConflictError("ineligible team statement")
            if candidate["entities"]:
                target, contrary, close = await _targets(run, [candidate], curated)
                proposal.update(comparison_fields(curated, target, contrary, close))
                key = equivalence(candidate)
                if key and not target:
                    # The first item in this batch becomes the workspace
                    # owner. It is still a team item at admission time.
                    if key in owners:
                        proposal["_batchTarget"] = owners[key]
                        proposal.update(comparison_fields(curated, None, None, False))
                    else:
                        owners[key] = item["id"]
        elif memory.config.curation.redact is None:
            raise ConfigError("team summaries require a redaction hook")
        proposals.append(proposal)
    return proposals


async def _write(memory: Memory, proposal: dict, items: Sequence[dict], *, review_agents: Sequence[str] = (),
                 replace: dict | None = None) -> bool:
    """Recheck every member and its revision before letting the queue reference it."""
    label = LABELS[proposal["kind"]]
    query = proposal_write(label, replace is not None)
    params = dict(members=[{"id": item["id"], "rev": item["rev"]} for item in items],
                  redacted=memory.config.curation.redact is not None and "reviewText" in proposal,
                  item=proposal["itemId"], id=proposal["id"], fields=proposal)
    if replace is not None:
        params.update(prior=replace["id"], expected=replace)
    ops = [(query, params)]
    # The guarded write can match no members. Only charge if it created the proposal.
    for agent in review_agents:
        ops.append((REVIEW_CHARGE, dict(
            proposal=proposal["id"], id=quota_id(proposal["createdAt"], agent, review=True),
            limit=memory.config.curation.max_review_per_agent_per_day, amount=1)))
    if label == "Statement":
        ops.append((Q.PROPOSAL_SUPPORT, {"ids": [proposal["id"]]}))
    if proposal["targetId"]:
        ops.append((Q.PROPOSAL_TARGET, dict(id=proposal["id"], target=proposal["targetId"])))
    if not await commit(memory, dict(proposal, **support(items)), ops):
        return False
    return bool(await memory._read(
        "MATCH (p:Proposal {id:$id}) WHERE p.status='proposed' AND p.inputs=$inputs "
        "AND p.supportRevs=$revs RETURN p.id AS id",
        {"id": proposal["id"], "inputs": proposal["inputs"], "revs": proposal["supportRevs"]}))


async def _discard(memory: Memory, proposal: dict) -> None:
    """Only an undecided row may disappear. Never overwrite a completed decision."""
    await memory._write_metadata([(
        "MATCH (p:Proposal {id:$id, status:'proposed'}) DETACH DELETE p", {"id": proposal["id"]})])


class _Stage:
    name = "curation"
    calls_model = False


class _Admission:
    """Track separate review and automatic allowances across the groups in one pass."""

    def __init__(self, run: StageRun, cursor: Cursor):
        self.run, self.cursor = run, cursor
        self.agents: list[str] = []
        self.spent = Counter()
        self.review_spent = Counter()
        self.review_day = None

    async def include(self, agents: set[str]) -> None:
        if new := sorted(agents.difference(self.agents)):
            self.agents.extend(new)
            self.spent.update(await _today(self.run.memory, new))
            self.review_day = None

    async def consider(self, items: list[dict], previous: dict | None, inputs: dict, curated: list[dict]) -> bool:
        """Return true only for a new workspace fact that can affect later comparisons."""
        run, cursor = self.run, self.cursor
        memory, config = run.memory, run.memory.config.curation
        head = items[0]
        value = score(inputs)
        if previous and previous["status"] == "rejected":
            if abs(previous["score"] - value) <= config.reopen_delta:
                cursor.cover(items)
                return False
            previous = None  # Preserve the earlier decision when reopening.
        try:
            target, contrary, close = await _targets(run, items, curated)
        except UserForgotten:
            run.drop("the user is being forgotten")
            return False
        inputs["contradicts_curated"] = int(contrary is not None)
        band = _band(items, inputs, value, config, self.spent)
        if band is None:
            if previous:
                await _discard(memory, previous)
            cursor.cover(items)
            return False

        # A refresh is exempt even if changing the evidence requires a new id.
        unscored = value < config.review_at and any(
            code in inputs["blocked"] for code in CLAIM_BLOCKS)
        review_agents = inputs["agent_ids"] if unscored and not previous else []
        created = None
        if review_agents:
            limit = config.max_review_per_agent_per_day
            created = memory._now()
            day = created.astimezone(timezone.utc).date()
            if day != self.review_day:
                self.review_spent = await _today(memory, self.agents, review_time=created)
                self.review_day = day
            if any(self.review_spent[a] >= limit for a in review_agents):
                cursor.cover(items, cursor.review)
                return False

        reviewed = dict(supportIds=[i["id"] for i in items], supportRevs=[i["rev"] for i in items],
                        **comparison_fields(curated, target, contrary, close))
        if "content" in head:
            text = await prepare_summary(run, cursor, items, previous, inputs)
            if text is None:
                return False
            reviewed["reviewText"] = text
        replace = None
        if previous and (any(previous.get(k) != v for k, v in reviewed.items())
                         or ("reviewText" in reviewed and not reviewed_summary(previous, config))):
            replace, previous = previous, None
        proposal = dict(reviewed, kind=head["kind"], itemId=head["id"], agentId=head["agentId"],
                        id=previous["id"] if previous else keys.new_id(),
                        createdAt=previous["createdAt"] if previous else created or memory._now(),
                        score=value, inputs=json.dumps(inputs, sort_keys=True), band=band,
                        targetSpace="org:", stage="curation", status="proposed")
        if not previous or any(previous.get(k) != v for k, v in proposal.items()):
            try:
                if not await _write(memory, proposal, items, replace=replace, review_agents=review_agents):
                    return False
            except GuardRefused as refusal:
                if refusal.reason != "quota":
                    raise
                cursor.cover(items, cursor.review)
                return False
            self.review_spent.update(review_agents)
            run.count("proposals")
        if band == "promote":
            return await self._promote(items, proposal, inputs)
        cursor.cover(items, cursor.auto if "daily_cap" in inputs["blocked"] else None)
        return False

    async def _promote(self, items: list[dict], proposal: dict, inputs: dict) -> bool:
        memory = self.run.memory
        proposal["autoAgents"] = inputs["agent_ids"]
        try:
            await move(memory, Scope.workspace(), proposal, target="org:", reason=None, by=None, automatic=True)
        except (PromotionRefused, ConflictError, HookError):  # expected refusals; any other error is a bug
            self.run.drop("review")
            return False
        except GuardRefused as refusal:
            if refusal.reason != "quota":
                raise
            inputs["blocked"].append("daily_cap")
            await memory._write_metadata([(
                "MATCH (p:Proposal {id:$id, status:'proposed'}) SET p.band='review', p.inputs=$inputs",
                dict(id=proposal["id"], inputs=json.dumps(inputs, sort_keys=True)))])
            self.cursor.cover(items, self.cursor.auto)
            return False
        self.spent.update(inputs["agent_ids"])
        self.run.count("promoted")
        self.cursor.cover(items)
        return not proposal["targetId"]


async def execute(memory: Memory, scope: Scope | None, budget: FlushBudget | None = None, *,
                  full: bool = False) -> StageReport:
    """Consider each equivalent set once. Callers hold the flush lock."""
    run = StageRun(memory, _Stage(), asyncio.Semaphore(1), budget=budget)
    if not run.checkpoint():
        return run.report()
    started = memory._timer()
    cursor = Cursor(memory, full)
    candidates, curated = await catalogue(memory, cursor)
    pending = {}
    summaries = await summaries_for(memory, scope, cursor, pending)
    hidden = await memory._forget.excluded_users()
    verdicts, owners = {}, {}
    admission = _Admission(run, cursor)
    queue = []

    async def enqueue(statements, summaries=(), *, after=()):
        if statements:
            # Evidence attaches sources to the candidates. Its siblings need only the ids.
            ids = tuple(statements)
            async with read_group() as reads:
                proposals = reads.create_task(pending_for(memory, "Statement", ids))
                votes = reads.create_task(_evidence(memory, statements, hidden=hidden, known_runs=verdicts))
                contributors = reads.create_task(owner_index(memory, "Statement", ids))
            pending.update(proposals.result())
            verdicts.update(votes.result())
            owners.update(contributors.result())
        groups = defaultdict(list)
        ordered = sorted(statements.values(), key=lambda row: (row["agentId"], row["id"]))
        for item in [*ordered, *summaries]:
            groups[group_key(item)].append(item)
        new_agents = set()
        for pos, (key, items) in enumerate(groups.items()):
            # A full pass visits each group at its first (agent, id), then summaries.
            # A new workspace fact only affects comparisons later in that order.
            first = items[0]
            order = (1, pos) if "content" in first else (0, first["agentId"], first["id"])
            if order <= after:
                continue
            heappush(queue, (order, items))
            group = fingerprint({"group": key})
            for item in items:
                new_agents.add(item["agentId"])
                cursor.record(LABELS[item["kind"]], item["id"], tokens=dependencies(item),
                              group=group, skipped="retry")
        await admission.include(new_agents)

    await enqueue(candidates, summaries)
    while queue:
        order, items = heappop(queue)
        if not any(selected(scope, item) for item in items):
            continue
        if not run.checkpoint():
            break
        if LABELS[items[0]["kind"]] == "Statement":
            users = support_users(support(items), owners)
            if (users is None or hidden.intersection(users) or any(memory._forget.interrupted(u) for u in users)
                    or any(item.get("_hidden") for item in items)):
                run.drop("the user is being forgotten")
                continue
        # Keep a stable representative if more agents corroborate an existing proposal.
        items.sort(key=lambda item: (item["id"] not in pending, item["agentId"], item["id"]))
        representative = items[0]["id"]
        for item in items[1:]:
            if item["id"] in pending:
                await _discard(memory, pending[item["id"]])
        if await admission.consider(items, pending.get(representative), _inputs(items, verdicts), curated):
            # A move mints a revision and may replace the searchable text.
            for fact in (await load_statements(memory, "Curated", [representative])).values():
                curated.append(fact)
                extra = await cursor.related("Statement", tokens=dependencies(fact))
                if extra:
                    await enqueue(await expand_groups(memory, cursor, extra, curated), after=order)
    await cursor.finish()
    run.drop("review_cap", await cursor.review_drops(scope))
    return run.report(started=started)
