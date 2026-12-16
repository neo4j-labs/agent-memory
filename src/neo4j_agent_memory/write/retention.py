"""Retention by age and by relevance: an after-pass step of `flush()` that sets each subject
item of a user to active, `demoted` or `archived`, keeps every item in the graph, and brings
items back when the reason no longer holds.

This is not `Memory.forget`, which deletes memory at the caller's request (ADRs 0080, 0100).

The state of each item is a pure function (`states`) of the user's items, links, salience
scores, recorded retrievals, the caller's `kept` marks, the reference time and the
configuration. Every flush with the step on reads every user's items, computes their states
and writes only what differs from the store, so a second flush writes nothing. One
transaction per user, opened by the analysis record's lock (ADR 0105). No model, no embedding,
no Graph Data Science; portable Cypher on both backends. Imported only while
`retention.enabled` is on.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._forget import ErasureVersion
from neo4j_agent_memory._write_batch import WriteOutcome
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.keys import normalise_name
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write import analyse

if TYPE_CHECKING:
    from neo4j_agent_memory.config import RetentionConfig
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

RETENTION = "retention"
DEMOTED, ARCHIVED, KEPT = "demoted", "archived", "kept"
SEVERITY = {None: 0, DEMOTED: 1, ARCHIVED: 2}
# A fixed order: the reason recorded is the first of these that gives the winning state.
REASONS = ("covered:superseded", "age:superseded", "covered:statements", "covered:reflection", "age",
           "never_retrieved", "low_salience")
SUPERSESSION = frozenset({"covered:superseded", "age:superseded"})
POLICY = {"age": "age", "age:superseded": "age"}  # every other reason is the relevance policy's
LABEL = {"message": "Message", "statement": "Statement", "observation": "Observation"}
DAY = 86400.0


# --- The pure part: what each item's state is ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Item:
    """One message, statement or observation of the user as the step sees it."""

    id: str
    kind: str  # message, statement or observation
    own: datetime | None  # createdAt, saidAt or endTime
    subject: bool = True  # whether the policies may give it a state at all
    standing: bool = False  # a preference of kind `preference`: only the supersession rules apply
    key: tuple | None = None  # a statement's repeat key
    salience: float | None = None
    kept: bool = False
    retrieved_at: datetime | None = None
    retrievals: int = 0
    conversation_id: str | None = None


@dataclass(frozen=True, slots=True)
class Decision:
    state: str | None  # None (active), demoted, archived or kept
    reason: str | None
    policy: str | None
    touched: datetime | None  # the touch time that decided it


@dataclass
class Inputs:
    """Everything `states` reads, for one user."""

    ref: datetime
    items: dict[str, Item]
    sources: dict[str, list[str]] = field(default_factory=dict)  # statement -> messages it was drawn from
    successors: dict[str, list[tuple[str, datetime | None]]] = field(default_factory=dict)  # closed links
    restates: dict[str, list[datetime | None]] = field(default_factory=dict)  # RESTATES partners' saidAt
    covered_observations: set[str] = field(default_factory=set)  # listed by a live reflection
    reads: int = 0  # recorded context() calls of the user


def repeat_key(row: Mapping[str, Any]) -> tuple | None:
    """A statement's repeat key, with the stored `denial`; None when a part is empty."""
    labels = row.get("labels") or ()
    denial = bool(row.get("denial"))
    parts = [row.get(name) for name in ("subject", "predicate", "object")]
    if "Fact" in labels and (row.get("kind") == "property" or all(isinstance(p, str) and p for p in parts)):
        normed = [normalise_name(p) if isinstance(p, str) else "" for p in parts]
        if not all(normed):
            return None
        return ("property" if row.get("kind") == "property" else "fact", *normed, denial)
    if "Decision" in labels:
        kind = "decision"
    elif "Rule" in labels:
        kind = "rule"
    elif "Preference" in labels:
        kind = row.get("kind") or "preference"
    else:
        kind = "fact"
    text = " ".join(str(row.get("text") or row.get("preference") or "").lower().split())
    return (kind, text, denial) if text else None


def _days(later: datetime, earlier: datetime) -> float:
    return max(0.0, (later - earlier).total_seconds() / DAY)


def _latest(*times: datetime | None) -> datetime | None:
    present = [t for t in times if t is not None]
    return max(present) if present else None


def states(inputs: Inputs, config: RetentionConfig) -> dict[str, Decision]:
    """Each item's decision."""
    ref, items = inputs.ref, inputs.items
    statements = {i: x for i, x in items.items() if x.kind == "statement"}
    # restated(s): the latest later saidAt of a statement with its key or a RESTATES partner.
    by_key: dict[tuple, list[datetime]] = defaultdict(list)
    for s in statements.values():
        if s.key is not None and s.own is not None:
            by_key[s.key].append(s.own)
    restated: dict[str, datetime | None] = {}
    for i, s in statements.items():
        if s.own is None:
            restated[i] = None
            continue
        later = [t for t in by_key.get(s.key, ()) if t > s.own] if s.key is not None else []
        later += [t for t in inputs.restates.get(i, ()) if t is not None and t > s.own]
        restated[i] = max(later) if later else None
    drawn: dict[str, list[str]] = defaultdict(list)  # message -> statements drawn from it
    for statement, messages in inputs.sources.items():
        for message in messages:
            drawn[message].append(statement)

    def touch(x: Item) -> datetime | None:
        if x.kind == "statement":
            return _latest(x.own, restated.get(x.id), x.retrieved_at)
        if x.kind == "message":
            return _latest(x.own, *(restated.get(s) for s in drawn.get(x.id, ())), x.retrieved_at)
        return _latest(x.own, x.retrieved_at)

    touches = {i: touch(x) for i, x in items.items()}
    rules = set(config.relevance_rules) if config.by_relevance else set()
    min_age = config.relevance_min_age_days

    def age(i: str) -> float | None:
        t = touches[i]
        return None if t is None else _days(ref, t)

    # Rules other than supersession (the base state).
    found: dict[str, dict[str, str]] = defaultdict(dict)  # id -> reason -> state
    for i, x in items.items():
        if not x.subject or x.kept:
            continue
        a = age(i)
        if config.by_age and not x.standing and a is not None:
            if a >= config.archive_after_days:
                found[i]["age"] = ARCHIVED
            elif a >= config.demote_after_days:
                found[i]["age"] = DEMOTED
        if ("low_salience" in rules and x.kind != "observation" and not x.standing and x.salience is not None
                and x.salience <= config.salience_floor and a is not None and a >= min_age):
            found[i]["low_salience"] = DEMOTED
        if ("never_retrieved" in rules and not x.standing and inputs.reads >= config.min_reads and not x.retrievals
                and a is not None and a >= min_age):
            found[i]["never_retrieved"] = DEMOTED

    def base(i: str) -> str | None:
        return max((state for reason, state in found.get(i, {}).items() if reason not in SUPERSESSION),
                   key=SEVERITY.__getitem__, default=None)

    # A statement's cover is valid when a closed successor, or one of its own, is not
    # archived by a rule other than supersession. Each statement is visited once.
    valid: dict[str, bool] = {}

    def valid_cover(i: str, path: frozenset[str] = frozenset()) -> bool:
        if i in valid:
            return valid[i]
        if i in path:
            return False
        ok = i in statements and base(i) != ARCHIVED
        if not ok:
            ok = any(valid_cover(t, path | {i}) for t, _ in inputs.successors.get(i, ()))
        if not path:
            valid[i] = ok
        return ok

    for i, s in statements.items():
        links = inputs.successors.get(i)
        if not links or not s.subject or s.kept:
            continue
        times = [t for _, t in links if t is not None]
        superseded_at = min(times) if times else None
        if (restated_at := restated[i]) is not None and (superseded_at is None or restated_at > superseded_at):
            continue  # restated after its replacement: not superseded
        if not any(valid_cover(t) for t, _ in links):
            continue
        since = _days(ref, superseded_at) if superseded_at is not None else 0.0
        if config.by_age:
            found[i]["age:superseded"] = ARCHIVED if since >= config.superseded_archive_after_days else DEMOTED
        if "superseded" in rules and since >= min_age:
            found[i]["covered:superseded"] = ARCHIVED

    def final(i: str) -> str | None:
        return max(found.get(i, {}).values(), key=SEVERITY.__getitem__, default=None)

    def shown_elsewhere(s: str) -> bool:
        """A statement drawn from a message is retrievable, or archived only by supersession with a valid cover."""
        return final(s) != ARCHIVED or base(s) != ARCHIVED

    for i, x in items.items():
        if not x.subject or x.kept:
            continue
        a = age(i)
        if x.kind == "message" and "covered_message" in rules and a is not None and a >= min_age:
            own = drawn.get(i, ())
            if own and all(shown_elsewhere(s) for s in own):
                found[i]["covered:statements"] = ARCHIVED
        if x.kind == "observation" and "covered_observation" in rules and a is not None and a >= min_age:
            if i in inputs.covered_observations:
                found[i]["covered:reflection"] = ARCHIVED

    out: dict[str, Decision] = {}
    for i, x in items.items():
        if x.kept:
            out[i] = Decision(KEPT, "kept:caller", "caller", touches[i])
            continue
        state = final(i)
        if state is None:
            out[i] = Decision(None, None, None, touches[i])
            continue
        reason = next(r for r in REASONS if found[i].get(r) == state)
        out[i] = Decision(state, reason, POLICY.get(reason, "relevance"), touches[i])
    return out


# --- The step ------------------------------------------------------------------------------------


def check(memory: Memory) -> None:
    """The step's preflight: before anything is read or written."""
    config, root = memory.config.retention, memory.config
    if not (config.by_age or config.by_relevance):
        raise ConfigError("retention.enabled is on with neither retention.by_age nor retention.by_relevance: "
                          "the step would write nothing")
    if not config.by_relevance:
        return
    rules = set(config.relevance_rules)
    if "low_salience" in rules and not root.salience.enabled:
        raise ConfigError("retention.relevance_rules includes 'low_salience', which reads the scores "
                          "salience.enabled writes; switch salience.enabled on or leave the rule out")
    if "never_retrieved" in rules and not config.record_retrievals:
        raise ConfigError("retention.relevance_rules includes 'never_retrieved', which needs "
                          "retention.record_retrievals: without it no retrieval is ever recorded")
    if "covered_message" in rules and "message" in config.kinds and not root.context.statements:
        raise ConfigError("retention.relevance_rules includes 'covered_message', which leaves out a user turn "
                          "because the Statements section shows its statements; switch context.statements on "
                          "or leave the rule out")


class _RetentionState(Enum):
    CURRENT = "current"
    DEFERRED = "deferred"


_PENDING_COMMITS: set[asyncio.Task[WriteOutcome]] = set()


def _commit_finished(task: asyncio.Task[WriteOutcome]) -> None:
    _PENDING_COMMITS.discard(task)
    if not task.cancelled():
        task.exception()


@dataclass
class _Reservation:
    memory: Memory
    user: str
    entry: Mapping[str, Any] | None

    def restore(self) -> None:
        if self.entry is not None and not self.memory._forget.interrupted(self.user):
            _merge_back(self.memory._retrievals, self.user, self.entry)
        self.entry = None

    async def commit(self, write: Callable[[], Awaitable[WriteOutcome]]) -> WriteOutcome:
        entry, self.entry = self.entry, None
        owner = _Reservation(self.memory, self.user, entry)

        async def settle() -> WriteOutcome:
            try:
                outcome = await write()
            except BaseException as error:
                if not getattr(error, "committed", False):
                    owner.restore()
                raise
            if outcome not in (WriteOutcome.COMMITTED, WriteOutcome.ERASED):
                owner.restore()
            return outcome

        if entry is None:
            return await write()
        task = asyncio.create_task(settle())
        _PENDING_COMMITS.add(task)
        task.add_done_callback(_commit_finished)
        return await asyncio.shield(task)


class RetentionStep:
    """The runner's view of the step: no model, no embedding, no GDS (no `gds_value`)."""

    name = RETENTION
    model = None
    prompt = RETENTION
    calls_model = False
    structured_output = False
    embeds = False

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.retention

    async def check_store(self, memory: Memory) -> None:
        check(memory)

    def run_config(self) -> str:
        c = self.config
        values = {name: getattr(c, name) for name in c.__slots__
                  if name not in ("enabled", "record_retrievals", "buffer_ids", "batch_rows")}
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        fingerprint = self.run_config()
        buffer = memory._retrievals if memory._retrievals is not None else None
        over = memory._retrievals_dropped
        if over:
            run.drop("retrievals_over_buffer", over)
            memory._retrievals_dropped = 0
        now = memory._now()
        clock_ref = (now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
                     if self.config.reference == "clock" else None)
        selection = run.selection
        references = selection.query(Q.RETENTION_REFERENCES, Q.RETENTION_REFERENCES_IN_SCOPE)
        users = {row["userId"] for row in await memory._read(references, selection.params())
                 if isinstance(row["userId"], str) and row["userId"]}
        for user in sorted(users):
            if not run.checkpoint():
                break
            reserved = _Reservation(memory, user, buffer.pop(user, None) if buffer is not None else None)
            outcome: _RetentionState | WriteOutcome = _RetentionState.DEFERRED
            try:
                version = await memory._forget.version(user)
                if version is None:
                    outcome = WriteOutcome.ERASED
                    continue
                if reserved.entry is not None and reserved.entry["version"] != version:
                    reserved.entry = None
                params = selection.params() if selection.scope is not None else Scope(user).params()
                reference = await memory._read(Q.RETENTION_REFERENCES_IN_SCOPE, params)
                latest = reference[0]["reference"] if reference else None
                if not isinstance(latest, datetime):
                    run.count("users_without_time")
                    continue
                if clock_ref is None and latest > now:
                    run.count("users_future_reference")
                outcome = await self._one(run, user, clock_ref or min(latest, now), fingerprint, version, reserved)
            except Exception as error:  # noqa: BLE001 - report this user's failure and continue
                if getattr(error, "committed", False):
                    outcome = WriteOutcome.COMMITTED
                run.failed.append(f"user {user}: {type(error).__name__}: {error}"[:analyse.ERROR_CHARS])
                continue
            finally:
                if outcome not in (_RetentionState.CURRENT, WriteOutcome.COMMITTED, WriteOutcome.ERASED):
                    reserved.restore()

            if outcome is _RetentionState.CURRENT:
                run.count("users_current")
            elif outcome is WriteOutcome.COMMITTED:
                run.count("users_run")
                run.windows += 1

    async def _one(self, run: StageRun, user: str, ref: datetime, fingerprint: str,
                   version: ErasureVersion, reserved: _Reservation, *, claimed: bool = False) -> _RetentionState | WriteOutcome:
        memory, config = run.memory, self.config
        params = {"userId": user}
        record_id = analyse.record_id(RETENTION, user)
        records = await memory._read(Q.RETENTION_RECORD_READ, {"recordId": record_id})
        record = records[0] if records else None
        rows: dict[str, list[dict[str, Any]]] = {kind: [] for kind in LABEL}
        rows["message"] = await memory._read(Q.RETENTION_MESSAGES, params)
        rows["statement"] = await memory._read(Q.RETENTION_STATEMENTS, params)
        rows["observation"] = await memory._read(Q.RETENTION_OBSERVATIONS, params)
        sources_rows = await memory._read(Q.RETENTION_STATEMENT_SOURCES, params)
        links = await memory._read(Q.RETENTION_SUPERSESSIONS, params)
        restates = await memory._read(Q.RETENTION_RESTATES, params)
        reflections = await memory._read(Q.RETENTION_REFLECTIONS, params)

        retrieval_at = {"history": ref}.get(config.reference)
        got = dict((reserved.entry or {}).get("ids", {}))
        reads = int((reserved.entry or {}).get("reads", 0))
        inputs = build_inputs(ref, rows, sources_rows, links, restates, reflections, config,
                              int((record or {}).get("reads") or 0) + reads, got, retrieval_at)
        decisions = states(inputs, config)
        digest = inputs_digest(inputs, fingerprint)

        counts: Counter[str] = Counter()
        ops: list[tuple[str, Mapping[str, Any]]] = []
        # The recorded retrievals, each id under its own label (another label matches nothing).
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        stored = {row["id"]: (kind, row) for kind, kind_rows in rows.items() for row in kind_rows}
        for i, (count, at) in sorted(got.items()):
            if i in stored:
                by_label[LABEL[stored[i][0]]].append({"id": i, "count": int(count), "at": at or retrieval_at or ref})
        for label, label_rows in by_label.items():
            ops += _chunks(Q.RETENTION_RETRIEVALS[label], params, label_rows, config.batch_rows)
            counts["retrievals"] += len(label_rows)
        sets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        clears: dict[str, list[dict[str, Any]]] = defaultdict(list)
        touches: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for i, decision in decisions.items():
            kind, row = stored[i]
            label, item = LABEL[kind], inputs.items[i]
            old = row.get("state")
            if decision.state == KEPT:
                continue  # the caller's mark; no policy changes it
            if decision.state is None:
                if not item.subject and old not in (DEMOTED, ARCHIVED):
                    continue  # never subject: nothing of the step is kept on it
                touched = decision.touched if (decision.touched and item.own and decision.touched > item.own) else None
                if old in (DEMOTED, ARCHIVED):
                    clears[label].append({"id": i, "touchedAt": touched})
                    counts["returned"] += 1
                elif row.get("touchedAt") != touched:
                    touches[label].append({"id": i, "touchedAt": touched})
                    counts["touched"] += 1
                continue
            if (old, row.get("reason"), row.get("policy"), row.get("touchedAt")) == (
                    decision.state, decision.reason, decision.policy, decision.touched):
                continue
            since = row.get("since") if old == decision.state and row.get("since") is not None else ref
            sets[label].append({"id": i, "state": decision.state, "reason": decision.reason,
                                "policy": decision.policy, "since": since, "touchedAt": decision.touched})
            if old != decision.state or row.get("reason") != decision.reason:
                counts[decision.state] += 1
                counts[f"{decision.state}:{decision.reason}"] += 1
        now = memory._now()
        for table, statement in ((sets, Q.RETENTION_SET), (clears, Q.RETENTION_CLEAR), (touches, Q.RETENTION_TOUCH)):
            for label, label_rows in table.items():
                extra = {"now": now} if table is sets else {}
                ops += _chunks(statement[label], {**params, **extra}, label_rows, config.batch_rows)
        current = (record is not None and record.get("runConfig") == fingerprint and record.get("runHash") == digest)
        if not ops and current:
            return _RetentionState.CURRENT
        # Retention discovers pending work by comparing decisions with stored
        # marks. A peer holding the claim must leave our retrieval buffer intact.
        if not claimed and run.budget is not None:
            latest = await run.claim_user(user)
            if latest is None:
                return _RetentionState.DEFERRED
            if ErasureVersion.from_row(latest) != version:
                return WriteOutcome.ERASED
            if latest["runHash"] != (record or {}).get("runHash"):
                # Another worker made progress during discovery. Recompute once
                # with its committed marks, still holding the claim.
                return await self._one(run, user, ref, fingerprint, version, reserved, claimed=True)
        size = sum(len(r) for r in rows.values())
        ops = [analyse.lock_op(memory, RETENTION, user), *ops,
               analyse.record_op(memory, RETENTION, user, fingerprint, size, digest),
               (Q.RETENTION_RECORD_EXTRA, {"recordId": record_id, "reference": ref, "reads": reads})]
        outcome = await reserved.commit(lambda: run.write_for_user(user, ops, condition=version.condition(user)))
        if outcome is WriteOutcome.COMMITTED:
            for name, count in counts.items():
                run.count(name, count)
        return outcome


def _chunks(statement: str, params: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
            size: int) -> list[tuple[str, Mapping[str, Any]]]:
    return [(statement, {**params, "rows": list(rows[start:start + size])}) for start in range(0, len(rows), size)]


def _merge_back(buffer: dict[str, Any] | None, user: str, recorded: Mapping[str, Any]) -> None:
    if buffer is None:
        return
    version = recorded["version"]
    entry = buffer.setdefault(user, {"reads": 0, "ids": {}, "version": version})
    if entry["version"] != version:
        return
    entry["reads"] += int(recorded.get("reads", 0))
    for i, (count, at) in recorded.get("ids", {}).items():
        old = entry["ids"].get(i, (0, None))
        entry["ids"][i] = (old[0] + count, _latest(old[1], at))


def _subject_statement(row: Mapping[str, Any], sources: int) -> tuple[bool, bool]:
    """(subject, standing) for a statement row."""
    labels = row.get("labels") or ()
    if "Rule" in labels or row.get("origin") is not None or not sources:
        return False, False
    if "Preference" in labels:
        kind = row.get("kind") or "preference"
        if kind == "instruction":
            return False, False
        return True, kind == "preference"
    return True, False


def build_inputs(ref: datetime, rows: Mapping[str, Sequence[Mapping[str, Any]]], sources_rows: Sequence[Mapping[str, Any]],
                 links: Sequence[Mapping[str, Any]], restates: Sequence[Mapping[str, Any]],
                 reflections: Sequence[Mapping[str, Any]], config: RetentionConfig, reads: int,
                 recorded: Mapping[str, tuple[int, datetime | None]] | None = None,
                 retrieval_at: datetime | None = None) -> Inputs:
    """The step's reads as `states` takes them, with the flush's recorded retrievals merged in."""
    recorded = recorded or {}
    kinds = set(config.kinds)
    sources: dict[str, list[str]] = defaultdict(list)
    for row in sources_rows:
        sources[row["statementId"]].append(row["messageId"])
    items: dict[str, Item] = {}

    def retrieval(row: Mapping[str, Any]) -> tuple[datetime | None, int]:
        at, count = row.get("retrievedAt"), int(row.get("retrievals") or 0)
        if row["id"] in recorded:
            n, when = recorded[row["id"]]
            at, count = _latest(at, when or retrieval_at or ref), count + int(n)
        return (at if isinstance(at, datetime) else None), count

    for row in rows.get("message", ()):
        at, count = retrieval(row)
        items[row["id"]] = Item(row["id"], "message", _time(row.get("createdAt")),
                                subject="message" in kinds and row.get("role") != "system", salience=_number(row.get("salience")),
                                kept=row.get("state") == KEPT, retrieved_at=at, retrievals=count,
                                conversation_id=row.get("conversationId"))
    for row in rows.get("statement", ()):
        at, count = retrieval(row)
        subject, standing = _subject_statement(row, len(sources.get(row["id"], ())))
        items[row["id"]] = Item(row["id"], "statement", _time(row.get("saidAt")), subject=subject and "statement" in kinds,
                                standing=standing, key=repeat_key(row), salience=_number(row.get("salience")),
                                kept=row.get("state") == KEPT, retrieved_at=at, retrievals=count)
    for row in rows.get("observation", ()):
        at, count = retrieval(row)
        items[row["id"]] = Item(row["id"], "observation", _time(row.get("endTime")), subject="observation" in kinds,
                                kept=row.get("state") == KEPT, retrieved_at=at, retrievals=count,
                                conversation_id=row.get("conversationId"))
    successors: dict[str, list[tuple[str, datetime | None]]] = defaultdict(list)
    for row in links:
        successors[row["earlierId"]].append((row["laterId"], _time(row.get("laterSaidAt"))))
    partners: dict[str, list[datetime | None]] = defaultdict(list)
    for row in restates:
        partners[row["id"]].append(_time(row.get("saidAt")))
    observations = {i: x for i, x in items.items() if x.kind == "observation"}
    covered: set[str] = set()
    for row in reflections:
        for i in row.get("sourceObsIds") or ():
            if i in observations and observations[i].conversation_id == row.get("conversationId"):
                covered.add(i)
    return Inputs(ref, items, dict(sources), dict(successors), dict(partners), covered, reads)


def inputs_digest(inputs: Inputs, fingerprint: str) -> str:
    """A hash of the content `states` reads, and of the step's values."""
    def iso(t: Any) -> Any:
        return t.isoformat() if isinstance(t, datetime) else t

    content = {
        "fingerprint": fingerprint, "ref": iso(inputs.ref), "reads": inputs.reads,
        "items": [[x.id, x.kind, iso(x.own), x.subject, x.standing, list(x.key) if x.key else None, x.salience,
                   x.kept, iso(x.retrieved_at), x.retrievals] for _, x in sorted(inputs.items.items())],
        "sources": sorted((s, sorted(m)) for s, m in inputs.sources.items()),
        "successors": sorted((s, sorted((t, iso(at)) for t, at in links)) for s, links in inputs.successors.items()),
        "restates": sorted((s, sorted(iso(t) for t in times if t is not None)) for s, times in inputs.restates.items()),
        "covered": sorted(inputs.covered_observations),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def _time(value: Any) -> datetime | None:
    return value if isinstance(value, datetime) else None


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

