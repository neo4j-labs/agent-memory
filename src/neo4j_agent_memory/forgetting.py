"""Content-free records of erasure and changes in visibility."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Mapping, NamedTuple, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory._write_batch import CommitCondition, WRITE_GUARD_REASONS, WriteOutcome
from neo4j_agent_memory.errors import ConflictError, NotFoundError, StaleError, VisibilityError
from neo4j_agent_memory.stores.base import GuardRefused, write_guarded
from neo4j_agent_memory.scope import Scope, _SessionScope, _validate_space
from neo4j_agent_memory.schema.erasure_records import erasure_id
from neo4j_agent_memory.spaces import _check_record

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

REASONS = ("user_request", "legal", "retention_expiry", "error")
Ref = tuple[str, str | None]
Op = tuple[str, dict[str, Any]]


class Tombstone(NamedTuple):
    identifier: str
    rev: str | None
    origin: str
    reason: str
    forgotten_at: datetime


def actor(scope: Scope, by: str | None, reason: str) -> tuple[str | None, str | None]:
    if reason not in REASONS:
        raise ValueError(f"reason must be one of {REASONS}")
    if isinstance(scope, _SessionScope):
        if by is not None:
            raise ValueError("by cannot be supplied through a session")
        principal = scope._session.principal
        return principal.id, principal.kind
    keys.check_by(by)
    if by is not None and not isinstance(by, str):
        raise ValueError("by must be a non-empty string")
    return by, None


async def forgotten(memory: Memory, refs: Iterable[Ref]) -> set[Ref]:
    """Return exactly the supplied references covered by a deletion record."""
    requested = set(refs)
    if not requested:
        return set()
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (t:Tombstone {identifier:id}) RETURN t.identifier AS identifier, t.rev AS rev",
        {"ids": sorted({i for i, _ in requested})},
    )
    held = {(r["identifier"], r["rev"]) for r in rows}
    return {(i, rev) for i, rev in requested if (i, None) in held or (i, rev) in held}


def erasure_op(user: str, at: datetime, reason: str) -> Op:
    return Q.FORGET_IMPORT_EVIDENCE, {"jobId": erasure_id(user), "at": at, "reason": reason}


async def erasure_evidence(memory: Memory, user_ids: Iterable[str]) -> list[dict]:
    return await memory._read(
        "UNWIND $refs AS ref MATCH (j:PipelineMeta {id:ref.id, workspaceId:''}) "
        "WHERE j.erasedAt IS NOT NULL RETURN ref.user AS user, j.erasureReason AS reason, j.erasedAt AS at",
        {"refs": [dict(id=erasure_id(u), user=u) for u in user_ids]},
    )


async def erasures(memory: Memory, user_ids: Iterable[str]) -> dict[str, datetime]:
    return {r["user"]: r["at"] for r in await erasure_evidence(memory, user_ids)}


# Curation, skill drafts and named slices must detect even a second erasure
# with the same cutoff. A missing job is a real version (None, 0).
JOB_READ = scoped(
    "UNWIND $ids AS key OPTIONAL MATCH (j:PipelineMeta {id:key, workspaceId:''}) "
    "RETURN key AS id, j.erasedAt AS erasedAt, j.nextStatement AS pending, "
    "coalesce(j.eraseGeneration,0) AS generation ORDER BY id", exact=True,
)
JOB_VERSIONS = Q._FORGET_LOCK + (
    "UNWIND $jobs AS row OPTIONAL MATCH (j:PipelineMeta {id:row.id, workspaceId:''}) "
    "WITH count(CASE WHEN j.nextStatement IS NOT NULL OR coalesce(j.eraseGeneration,0)<>row.generation "
    f"OR NOT coalesce({Q._erasure_unchanged('row.erasedAt')},false) THEN 1 END) AS changed "
)
GUARD_JOBS = JOB_VERSIONS + "WITH CASE WHEN changed=0 THEN 'committed' ELSE 'erased' END AS outcome RETURN outcome"


async def job_versions(memory: Memory, users: set[str]) -> list[dict] | None:
    ids = [erasure_id(u) for u in sorted(users)]
    rows = await memory._read(JOB_READ, {"ids": ids})
    if (len(rows) != len(ids) or {r["id"] for r in rows} != set(ids) or any(r["pending"] is not None for r in rows)
            or any(memory._forget.interrupted(u) for u in users)):
        return None
    return rows


async def tombstones(memory: Memory, *, spaces: Iterable[str], since: datetime | None = None):
    """Iterate deletion records for trusted export. Never export the private space key."""
    rows = await memory._read(
        "MATCH (t:Tombstone) WHERE t.space IN $spaces AND ($since IS NULL OR t.forgottenAt > $since) "
        "RETURN t.identifier AS identifier, t.rev AS rev, t.origin AS origin, t.reason AS reason, "
        "t.forgottenAt AS at ORDER BY at, identifier, rev", {"spaces": list(spaces), "since": since},
    )
    for row in rows:
        yield Tombstone(row["identifier"], row["rev"], row["origin"], row["reason"], row["at"])


async def withdrawal_op(memory: Memory, *, identifier: str, rev: str, space: str,
                        by: str | None = None, by_kind: str | None = None) -> Op:
    from neo4j_agent_memory.schema.v2 import read_origin

    _validate_space(space)
    if "*" in space or not identifier or not rev:
        raise ValueError("withdrawal requires an identifier, revision and exact space")
    origin = memory.origin or await read_origin(memory.store)
    props = {"identifier": identifier, "rev": rev, "space": space, "origin": origin,
             "withdrawnAt": memory._now(), "withdrawnBy": by, "withdrawnByKind": by_kind}
    return (Q.WITHDRAWAL_RECORD,
            {"id": keys.derived_id("withdrawal", origin, identifier, space, rev), "props": props})


async def write_withdrawal(memory: Memory, *, identifier: str, rev: str, space: str, by: str | None = None) -> None:
    """Record the space a revision left without deleting any content."""
    await memory._write_metadata([await withdrawal_op(memory, identifier=identifier, rev=rev, space=space, by=by)])


def tombstone_id(origin: str, identifier: str, rev: str | None) -> str:
    return keys.derived_id("tombstone", origin, identifier, rev or "")


def confirm_tombstone(tombstone: Op) -> Op:
    """Confirm the imported tombstone atomically, even if it already exists."""
    query, params = tombstone
    return query + " WITH t REMOVE t.provisionalEntry", params


def record_op(records: Iterable[Mapping[str, Any]], *, origin: str, reason: str, at: datetime,
              by: str | None, by_kind: str | None) -> Op:
    rows = []
    for item in records:
        identifier = item.get("identifier")
        if identifier:
            rev = item.get("revision")
            rows.append({"tombstoneId": tombstone_id(origin, identifier, rev),
                         "identifier": identifier, "space": item["space"], "rev": rev})
    return (
        Q.TOMBSTONE_RECORD,
        {"rows": rows, "origin": origin, "reason": reason, "at": at, "by": by, "byKind": by_kind},
    )


def remove_ops(label: str, identifier: str, *, history: bool = True) -> list[Op]:
    """Remove owned children before removing the node they are reached through."""
    return [(s, {"identifier": identifier}) for s in Q.erase_owned(label, history=history)]


def emptied(props: Mapping[str, Any]) -> dict[str, Any]:
    return {**{k: props[k] for k in ("identifier", "rev", "parentRevs", "revAt", "id", "head", "kind", "space")
               if k in props}, "emptied": True}


def archived_skill(props: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the skill's identity and version pointer without retaining erased text."""
    fields = ("id", "identifier", "rev", "revAt", "parentRevs", "space", "agentId", "userId",
              "latestVersionId", "origin", "createdAt", "updatedAt")
    # Only a published owner grants exact access to its older versions.
    if props.get("status") == "published" or props.get("retiredReason") == "forgotten":
        fields += ("publishedAt",)
    return {**{key: props[key] for key in fields if key in props}, "status": "archived", "retiredReason": "forgotten"}


async def _revision_ops(memory: Memory, label: str, props: dict, rev: str, *, head: bool) -> list[Op]:
    identifier = props["identifier"]
    params = {"identifier": identifier, "rev": rev}
    rows = await memory._read(
        f"MATCH (n:{label} {{identifier:$identifier}})-[:EARLIER_REVISION|HAS_VERSION]-(r) "
        "RETURN properties(r) AS props, labels(r) AS labels", {"identifier": identifier})
    for row in rows:
        item = row["props"]
        # Moving a skill mints a revision on the Skill itself. It still
        # serves the latest version, whose original revision stays intact.
        current_version = (label == "Skill" and "SkillVersion" in row["labels"]
                           and item["id"] == props.get("latestVersionId"))
        if item.get("rev") != rev and not (current_version and head):
            continue
        if "SkillVersion" in row["labels"]:
            ops = [
                ("MATCH (v:SkillVersion {id:$id})-[:HAS_STEP|HAS_COMPONENT]->(x) DETACH DELETE x", {"id": item["id"]}),
                (Q.ERASE_VERSION, {"id": item["id"], "props": emptied(item)}),
            ]
            if current_version:
                ops.append((Q.ERASE_ARCHIVE,
                            {**params, "props": archived_skill(props)}))
            return ops
        return [("MATCH (r:MemoryRevision {identifier:$identifier, rev:$rev}) SET r = $props",
                 {**params, "props": emptied(item)})]
    if head:
        kind = next((k for k in props["labels"] if k in ("Decision", "Fact", "Preference", "Rule")), label)
        # Keep only the routing state needed to protect earlier revisions,
        # erase them with their source and preserve the binding on a later edit.
        routing = {k: props[k] for k in ("boundUserId", "conversationId", "conflictId") if k in props}
        if label == "Statement" and props.get("forUserId"):
            # The empty head keeps the indexed erasure route to surviving
            # revisions. Decode it before reading or reviving a statement.
            routing["userId"] = props["forUserId"]
        if label in ("Observation", "Reflection") and props.get("userId") and props["space"].startswith("agent:"):
            routing["userId"] = props["userId"]
        if label in ("Observation", "Reflection") and props.get("curated"):
            # The access check for a shared summary needs this mark even for
            # an empty head, e.g. when retrying an acknowledged deletion.
            routing["curated"] = True
        shell = {**emptied(props), **routing, "kind": kind, "id": identifier + ":" + rev, "head": True}
        transfer = (f"MATCH (m:{label} {{identifier:$identifier}}) CREATE (r:MemoryRevision) SET r += $props "
                    "WITH m,r MATCH (m)-[:EARLIER_REVISION]->(prior:MemoryRevision) "
                    "CREATE (r)-[:EARLIER_REVISION]->(prior)")
        return [(transfer, {"identifier": identifier, "props": shell}),
                *remove_ops(label, identifier, history=False)]
    if any(rev in (p.get("parentRevs") or ()) for p in [props, *(r["props"] for r in rows)]):
        return []
    raise ConflictError("rev is not held or a parent of a held revision")


def retire_proposal(context: dict, *, removal: bool = False) -> dict:
    """Forget review material while preserving who took each action and when."""
    fields = dict(inputs="{}", supportIds=[], supportRevs=[], comparisonRevs=[], score=None,
                  reviewText=None, previousBinding=None, priorPromotion=None, previousConversation=None,
                  previousMessageIndex=None, textFrom=None, reason=None, demotionReason=None)
    if removal:
        return dict(fields, status="removed", removedAt=context["at"], removedBy=context["by"],
                    removedByKind=context["by_kind"], removalReason=context["reason"])
    return dict(fields, status="erased", erasedAt=context["at"], erasedBy=context["by"],
                erasedByKind=context["by_kind"])


def _removal_checks(items: Sequence[dict], members: Sequence[dict]) -> list[Op]:
    """Check the authorized versions and the complete membership, including newly attached members."""
    checks = []
    for label in dict.fromkeys(i["label"] for i in items):
        rows = [{key: i[key] for key in ("id", "identifier", "rev", "space")} for i in items if i["label"] == label]
        selection = (f"UNWIND $rows AS row MATCH (n:{label} {{id:row.id}}) "
                     "WHERE n.identifier=row.identifier AND n.space=row.space AND n.rev=row.rev AND n.curated=true "
                     "WITH count(n) AS found ")
        checks.append((selection, {"rows": rows, "expected": len(rows)}))
    owners = [i["id"] for i in items if i["label"] == "Statement"]
    if owners:
        selection = (
            "UNWIND $owners AS id MATCH (m:Statement)-[:PROMOTED_FROM]->(n:Statement {id:id}) "
            "WITH count(m) AS total, count(CASE WHEN m.mergedInto=id AND "
            "{owner:id, identifier:m.identifier, id:m.id, rev:m.rev, space:m.space} IN $members THEN m END) AS known "
            "WITH CASE WHEN total=known THEN total ELSE -1 END AS found "
        )
        checks.append((selection, {"owners": owners, "members": members, "expected": len(members)}))
    return checks


@asynccontextmanager
async def removal(memory: Memory, items: Sequence[dict], context: dict) -> AsyncIterator[list[Op]]:
    """Prepare the removal and report a stale selection only if its transaction fails."""
    owners = [i["id"] for i in items if i["label"] == "Statement"]
    members = await memory._read(
        "UNWIND $owners AS id MATCH (m:Statement)-[:PROMOTED_FROM]->(:Statement {id:id}) "
        "RETURN id AS owner, m.identifier AS identifier, m.id AS id, m.rev AS rev, m.space AS space",
        {"owners": owners})
    targets = [*items, *(dict(m, label="Statement") for m in members)]
    ids = [i["id"] for i in targets]
    previous = await memory._read(
        "UNWIND $owners AS id MATCH (s:Statement)-[r:SUPERSEDED_BY]->(:Statement {id:id}) "
        "WHERE r.closed=true RETURN DISTINCT s.id AS id", {"owners": owners})
    ops: list[Op] = [(
        "MATCH (p:Proposal) WHERE p.itemId IN $ids OR p.targetId IN $owners "
        "SET p += $changes" + Q._PRUNE_SUPPORT,
        dict(ids=ids, owners=owners, changes=retire_proposal(context, removal=True)),
    )]
    for item in targets:
        ops.extend(remove_ops(item["label"], item["identifier"]))
    if previous:
        ops.append((Q.RECONCILE_VALID_UNTIL, {"userId": None, "statementIds": [r["id"] for r in previous]}))
    ops.append(record_op(targets, **context))
    # Serialize with promotion and erasure across Memory instances. As with
    # proposal admission, a failed guard aborts the entire batch, including
    # tombstones and changes to earlier claims.
    checks = _removal_checks(items, members)
    abort = ("FOREACH (_ IN CASE WHEN found=$expected THEN [] ELSE [1] END | "
             "CREATE (:PipelineMeta {id:'store', workspaceId:''}))")
    guards = [(Q._FORGET_LOCK + query + abort, params) for query, params in checks]
    try:
        yield [*guards, *ops]
    except Exception:
        for query, params in checks:
            if await memory._read(query + "RETURN found=$expected AS ok", params) == [{"ok": False}]:
                raise StaleError("curated item or membership changed before removal") from None
        raise


class _DeletionPlan(NamedTuple):
    ops: list[Op]
    head_guard: Op | None = None

    async def commit(self, memory: Memory) -> bool:
        """Only an ordinary statement head can request a fresh lookup."""
        if self.head_guard is None:
            await memory._write_metadata(self.ops)
            return True
        batch = await memory._prepare_batch(self.ops, "metadata")
        try:
            await write_guarded(memory.store, [self.head_guard], batch, reasons=WRITE_GUARD_REASONS)
        except GuardRefused:
            return False
        return True


@asynccontextmanager
async def _published_head(memory: Memory, label: str, props: dict, context: dict,
                          ops: list[Op]) -> AsyncIterator[_DeletionPlan]:
    """Erase just this revision. Retain older revisions and independent members."""
    from neo4j_agent_memory.write.curation_queries import CHECK_ONE

    params = {k: props[k] for k in ("identifier", "rev", "space")}
    owner = f"MATCH (n:{label} {{identifier:$identifier, rev:$rev, space:$space, curated:true}}) "
    # A peer may have moved or edited the authorized head since lookup.
    # Serialize with curation and reject the entire batch if the head changed.
    before = [
        (Q._FORGET_LOCK + owner + CHECK_ONE, params),
        (owner + "MATCH (p:Proposal)-[:PROPOSES|TARGETS]->(n) "
         "SET p += $changes" + Q._PRUNE_SUPPORT, {**params, "changes": retire_proposal(context)}),
    ]
    if label == "Statement":
        # These members have their own identifiers. Deleting the owner will
        # detach the links, so restore visibility while we can still follow them.
        before.append((owner + "MATCH (m:Statement)-[:PROMOTED_FROM]->(n) "
                       "WHERE m.mergedInto=n.id REMOVE m.mergedInto", params))
        earlier = await memory._read(owner + "MATCH (s:Statement)-[:SUPERSEDED_BY {closed:true}]->(n) "
                                     "RETURN DISTINCT s.id AS id", params)
        if earlier:
            ops.append((Q.RECONCILE_VALID_UNTIL, {"userId": None, "statementIds": [r["id"] for r in earlier]}))
    try:
        yield _DeletionPlan([*before, *ops])
    except Exception:
        if not await memory._read(owner + "RETURN n.id AS id", params):
            raise StaleError("curated revision changed before forget") from None
        raise


@asynccontextmanager
async def _deletion_plan(memory: Memory, scope: Scope, label: str, props: dict, rev: str | None,
                         context: dict) -> AsyncIterator[_DeletionPlan]:
    """Plan one authorized lookup. Keep publication checks active through commit."""
    if label == "Entity" and props["space"] == "org:":
        from neo4j_agent_memory.write.remove_contributions import forget_entity

        entity_ops = await forget_entity(memory, props, rev, context)
        if entity_ops is not None:
            yield _DeletionPlan(entity_ops)
            return
        # The requested revision belongs to the entity, not a contribution.

    def tombstone() -> Op:
        return record_op([{**props, "revision": rev}], **context)

    reviewable = label in ("Statement", "Observation", "Reflection")
    published = reviewable and props.get("curated")
    guard = None
    if rev is None:
        if published:
            # Retire the entire promoted group even after curation is switched off.
            async with removal(memory, [dict(props, label=label)], context) as ops:
                yield _DeletionPlan(ops)
            return
        ops = remove_ops(label, props["identifier"])
    else:
        head = rev == props["rev"]
        ops = await _revision_ops(memory, label, props, rev, head=head)
        if not head:
            # A historical cut leaves the owner and its reviews alone.
            yield _DeletionPlan([*ops, tombstone()])
            return
        if label == "Statement" and not published:
            params = {k: props[k] for k in ("identifier", "rev", "space")}
            guard = Q.ERASE_STATEMENT_HEAD_GUARD, params

    if reviewable and props.get("space", "").startswith("agent:"):
        # A review row can hold a redacted summary or name an unmerged
        # supporter. Forget those copies in this batch.
        from neo4j_agent_memory._erase_levels import _proposals

        gone = {props["id"]}
        ops.extend(await _proposals(memory, gone, gone, {}, [], None, scope.user_id, context))
    ops.append(tombstone())
    if published:
        async with _published_head(memory, label, props, context, ops) as plan:
            yield plan
    else:
        yield _DeletionPlan(ops, guard)


async def _retired_here(memory: Memory, scope: Scope, identifier: str) -> bool:
    """Only acknowledge repeats in a space the caller can read and forget.

    A revision tombstone alone says nothing about visibility of its owner.
    For those repeats the caller must still find the owner or its empty head.
    """
    from neo4j_agent_memory._lookup import visibility
    from neo4j_agent_memory.search import _used

    f = await visibility(memory, scope)
    # Statements cover all four full-memory spaces, excluding run-only reads.
    query = ("MATCH (t:Tombstone {identifier:$identifier}) WHERE t.rev IS NULL AND "
             + f.visible("t", "Statement") + " RETURN t.space AS space")
    rows = await memory._read(query, _used(query, {**f.params, "identifier": identifier}))
    if not rows:
        return False
    if isinstance(scope, _SessionScope):
        try:
            _check_record(scope, "forget", rows[0]["space"])
        except VisibilityError:
            return False
    return True


async def forget_memory(memory: Memory, scope: Scope, identifier: str, *, reason: str,
                        rev: str | None, by: str | None) -> None:
    from neo4j_agent_memory._lookup import find_memory
    from neo4j_agent_memory.schema.manager import require_schema_record

    memory._writable()
    await require_schema_record(memory.store)
    scope._check_enabled(memory.config)
    if not isinstance(identifier, str):
        raise TypeError("identifier must be a string")
    try:
        identifier.encode("utf-8")
    except UnicodeError:
        raise NotFoundError(f"no memory {identifier!r}") from None
    context = await deletion_context(memory, scope, reason, by)
    async with memory._flush_lock(), memory._serial("revision:" + identifier):
        while True:
            try:
                label, props = await find_memory(memory, scope, identifier)
            except NotFoundError:
                if await _retired_here(memory, scope, identifier):
                    return
                raise
            if isinstance(scope, _SessionScope):
                _check_record(scope, "forget", props["space"])
            if rev is not None and (not isinstance(rev, str) or not rev):
                raise ValueError("rev must be a non-empty string")
            if await forgotten(memory, [(identifier, rev)]):
                return
            async with _deletion_plan(memory, scope, label, props, rev, context) as plan:
                if await plan.commit(memory):
                    return
            # An edit can turn the selected head into a historical revision.
            # Recheck visibility and plan the exact cut against its new owner.


async def deletion_context(memory: Memory, scope: Scope, reason: str, by: str | None) -> dict[str, Any]:
    from neo4j_agent_memory.schema.v2 import read_origin
    by, by_kind = actor(scope, by, reason)
    return {"origin": memory.origin or await read_origin(memory.store), "reason": reason,
            "at": memory._now(), "by": by, "by_kind": by_kind}


def transaction_target_queries(ops: list):
    """Select the same owners as a transactional delete, before its provenance edges go."""
    from neo4j_agent_memory._scope_filter import holds_fragment, scoped

    targets = {s.statement: (s.match, s.target) for s in Q.user_forget_steps() if s.revisions}
    for query in (Q.FORGET_DRAWN_USER_REFLECTIONS, Q.DELETE_MESSAGE_USER_REFLECTIONS_DRAWN,
                  Q.DELETE_MESSAGE_CONVERSATION_REFLECTIONS_DRAWN, Q.DELETE_MESSAGE_OBSERVATIONS_DRAWN,
                  Q.FORGET_CONVERSATION_RULES, Q.DELETE_MESSAGE_RULES, Q.DELETE_MESSAGE_STATEMENTS):
        if query not in Q.TRANSACTION_TARGETS:
            raise RuntimeError(f"Cypher rewrite missing erasure target for {query:.80}")
        targets[query] = Q.TRANSACTION_TARGETS[query]
    history = {Q.FORGET_CONVERSATION_RULES: Q.FORGET_CONVERSATION_HISTORY,
               Q.DELETE_MESSAGE_RULES: Q.DELETE_MESSAGE_HISTORY,
               Q.CLEAR_SCOPE_COMMUNITY_SUMMARIES: Q.CLEAR_SCOPE_COMMUNITY_TARGETS}
    for query, params in ops:
        if query in history:
            yield history[query], params
        if query not in targets:
            continue
        match, var = targets[query]
        text = match + f" RETURN DISTINCT {var}.identifier AS identifier, {var}.space AS space"
        yield scoped(text) if holds_fragment(text) else text, params


async def record_targets(memory: Memory, targets: Iterable[tuple[str, Mapping[str, Any]]], context: dict) -> list[Op]:
    """Read identifier, space and optional revision before the cut. Commit the result with the delete."""
    records = []
    for query, params in targets:
        refs = await memory._read(query, params)
        if query == Q.CLEAR_SCOPE_COMMUNITY_TARGETS:
            # One candidate per community, even with multiple earlier revisions.
            # The clearing statement shares this list with its target read.
            for row in refs:
                params["rows"].append({"id": row["id"], "at": context["at"], **keys.mint("communities")})
                records.extend({**row, "revision": rev} for rev in row["history"])
            refs = [r for r in refs if r["revision"]]
        records.extend(r for r in refs if r["identifier"])
    whole = {r["identifier"] for r in records if not r.get("revision")}
    records = [r for r in records if not r.get("revision") or r["identifier"] not in whole]
    return [record_op(records, **context)] if records else []


async def flush_progress(memory: Memory, scope: Scope, conversation: str, *,
                         message: dict | None = None) -> CommitCondition:
    """Capture progress before selecting owners, even when this caller has every stage off."""
    from neo4j_agent_memory.config import WRITE_STAGES

    params = {"conversationId": conversation, "userId": scope.user_id or None,
              "cursorIds": [keys.cursor_id(stage, conversation) for stage in WRITE_STAGES]}
    rows = await memory._read(Q.ERASE_PROGRESS, params)
    guard = Q.ERASE_PROGRESS_GUARD
    if message is not None and message["inputVersion"] is not None:
        guard = Q.DELETE_MESSAGE_GUARD
        params = {**params, "inputVersion": message["inputVersion"], "sliceId": message["slice"]}
    op = guard, {**params, "stageProgress": [row["checkpoint"] for row in rows]}
    return CommitCondition(op, WriteOutcome.PRECONDITION_FAILED)


async def transaction_records(memory: Memory, ops: list, context: dict) -> list[Op]:
    return await record_targets(memory, transaction_target_queries(ops), context)


async def message_deletion(memory: Memory, scope: Scope, params: dict, context: dict,
                           extra: list[Op], *, touch_inputs: bool) -> list[Op]:
    deletes = [(statement, params) for statement in Q.delete_message_statements(scope)]
    version = [(Q.DELETE_MESSAGE_TOUCH_SUMMARY_INPUTS, params)] if touch_inputs else []
    return [*version, *extra, *deletes, *await transaction_records(memory, deletes, context)]


def completed(user: str, context: dict) -> Op:
    return Q.FORGET_JOB_DELETE, {"jobId": erasure_id(user), "at": context["at"], "reason": context["reason"],
                                 "by": context["by"], "byKind": context["by_kind"]}
