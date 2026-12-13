"""Server-side validation. A journal operation has no authority of its own."""

from __future__ import annotations

import hashlib
import inspect
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

from neo4j_agent_memory import forgetting, keys, revisions
from neo4j_agent_memory._slice_format import string as _space_id
from neo4j_agent_memory.errors import IdConflictError, NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.journal import ALLOWED, _GENERATED, _MANY, _TIMES, candidate, dumps, on_success
from neo4j_agent_memory.outbox import JournalEntry, _dependencies, _step_traces
from neo4j_agent_memory.scope import Grant, Principal, SessionContext
from neo4j_agent_memory.session import _authorize, _bind
from neo4j_agent_memory.spaces import _allows, check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


class Reject(Exception):
    """Only these fixed reasons cross the wire. Never include an exception or a held item's text."""


_SCOPE_FIELDS = frozenset(("agent_id", "user_id", "conversation_id", "team_id", "workspace_id"))
_MESSAGE_FIELDS = frozenset(("role", "content", "metadata", "created_at", "id", "after_step_id", "token_count"))
_FORBIDDEN = frozenset(("origin", "space", "by", "scope", "session_id", "agent_id", "user_id",
                        "workspace_id", "team_id", *keys.STAMP_PROPERTIES))
_WRITES_MEMORY = frozenset(("long_term.add_fact", "long_term.add_preference", "long_term.add_entity",
                            "reasoning.record_decision"))
_KINDS = {"long_term.add_fact": "Fact", "long_term.add_preference": "Preference",
          "long_term.add_entity": "Entity", "reasoning.record_decision": "Decision"}


@dataclass
class _Receiving:
    memory: Memory
    entry: JournalEntry
    receipt: dict
    previous: dict | None
    written: bool = False


_PENDING: ContextVar[_Receiving | None] = ContextVar("receiving", default=None)


def _time(value: str, now: datetime, settings) -> datetime:
    time = datetime.fromisoformat(value)
    if (time.utcoffset() is None or time < now - timedelta(days=settings.max_age_days)
            or time > now + timedelta(seconds=settings.max_skew_seconds)):
        raise Reject("invalid")
    return time


def _valid_id(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_fields(args: dict, signature: inspect.Signature | None = None) -> None:
    """Check wire types before malformed values can reach a graph property or identity."""
    for key, value in args.items():
        if value is None and (signature.parameters[key].default is None if signature else
                              key in ("metadata", "token_count", "after_step_id")):
            continue
        if key in _TIMES or key in ("messages", "arguments", "result"):
            continue  # Converted separately or stored as arbitrary JSON.
        if key in ("entities", "rules", "influenced", "based_on", "alternatives"):
            valid = isinstance(value, (list, tuple)) and all(isinstance(i, str) and i for i in value)
        elif key == "success":
            valid = type(value) is bool
        elif key in ("duration_ms", "token_count"):
            valid = type(value) is int and -(2**63) <= value < 2**63
        elif key in ("metadata", "properties"):
            valid = isinstance(value, dict)
        elif key.endswith("_id") or key in ("id", "precedent", "identifier", "rev"):
            valid = _valid_id(value)
        else:
            valid = isinstance(value, str)
        if not valid:
            raise Reject("invalid")


def _message(data: dict, now: datetime, settings) -> dict:
    if (not isinstance(data, dict) or data.keys() - _MESSAGE_FIELDS
            or data.get("role") not in ("user", "assistant", "tool") or "id" not in data or "content" not in data):
        raise Reject("invalid")
    _validate_fields(data)
    return dict(data, created_at=_time(data["created_at"], now, settings))


def _arguments(entry: JournalEntry, fn, now: datetime, settings) -> tuple[dict, dict]:
    args = dict(entry.args)
    if args.keys() & _FORBIDDEN:
        raise Reject("invalid")
    if args.get("level") in ("team", "workspace"):
        raise Reject("forbidden")
    if entry.op in _MANY:
        args["messages"] = [_message(m, now, settings) for m in args["messages"]]
        if not args["messages"]:
            raise Reject("invalid")
    if entry.op == "short_term.add_message" and args.get("role") not in ("user", "assistant", "tool"):
        raise Reject("invalid")
    if entry.op in _GENERATED:
        identity, time = _GENERATED[entry.op]
        if (identity and not _valid_id(args.get(identity))) or (time and not args.get(time)):
            raise Reject("invalid")
    for name in args.keys() & _TIMES:
        if args[name] is not None:
            args[name] = _time(args[name], now, settings)
    if "properties" in args and args["properties"] is not None:
        if args["properties"].keys() & (_FORBIDDEN | {"journalId", "syncState", "priorSpace", "sliceId",
                                                       "pulledAt", "pendingLinks",
                                                       "curated", "promotedFrom", "identifier", "rev", "parentRevs"}):
            raise Reject("invalid")
        for value in args["properties"].values():
            if value is not None:
                values = value if isinstance(value, list) else [value]
                if (not all(type(v) in (str, float, int, bool) for v in values)
                        or any(type(v) is int and not -(2**63) <= v < 2**63 for v in values)
                        or len({type(v) for v in values}) > 1):
                    raise Reject("invalid")
    identity = {}
    if entry.op in _WRITES_MEMORY:
        value = args.pop("identifier")
        rev, parents = args.pop("rev"), args.pop("parentRevs")
        if (str(UUID(value)) != value or not _valid_id(rev) or not isinstance(parents, list)
                or rev in parents or len(set(parents)) != len(parents) or not all(map(_valid_id, parents))):
            raise Reject("invalid")
        identity = dict(identifier=value, rev=rev, parentRevs=parents)
    if "references" in args and entry.op not in ("reasoning.record_decision", "reasoning.add_step", "long_term.add_relationship"):
        raise Reject("invalid")
    refs = args.pop("references", {})
    if not isinstance(refs, dict) or not all(_valid_id(k) and _valid_id(v) for k, v in refs.items()):
        raise Reject("invalid")
    signature = inspect.signature(fn)
    signature.bind(**args)
    _validate_fields(args, signature)
    return args, identity


def _session(memory: Memory, entry: JournalEntry, principal: Principal, grants: tuple[Grant, ...],
             team_id: str | None):
    if entry.op not in ALLOWED:
        raise Reject("forbidden" if entry.op.startswith(("verdicts.", "review.", "curation.")) else "invalid")
    s = entry.scope
    if s.keys() - _SCOPE_FIELDS:
        raise Reject("invalid")
    if (not _space_id(s.get("user_id")) or s.get("agent_id") != principal.id
            or s.get("team_id") not in (None, team_id)):
        raise Reject("forbidden")
    conversation = s.get("conversation_id")
    if (conversation is None and entry.op == "forget") or s.get("workspace_id") is not None:
        raise Reject("forbidden")
    if conversation is not None and (not isinstance(conversation, str) or not conversation.strip()):
        raise Reject("invalid")
    context = SessionContext(conversation or entry.id, s["user_id"], principal.id, memory.origin, principal,
                             grants=grants, team_id=team_id)
    check(context, "write", "user:" + context.user_id)
    session = memory.session(context)
    fn = session if conversation else memory
    for part in entry.op.split("."):
        fn = getattr(fn, part)
    if conversation is None:
        # Reuse the session's grant and argument checks without manufacturing
        # a run or attributing the write to an anonymous program scope.
        session._scope = replace(session._scope, conversation_id=None)
        session.lookup = _bind(memory.lookup, session._scope, memory.config)
        fn = _bind(fn, session._scope, memory.config, workbench=entry.op.startswith("runs."))
    return session, fn


async def _check_times(memory: Memory, entry: JournalEntry, args: dict, now: datetime) -> None:
    _time(entry.created_at.isoformat(), now, memory.config.outbox)
    user = entry.scope["user_id"]
    erased = (await forgetting.erasures(memory, [user])).get(user)
    times = [args[k] for k in _TIMES if args.get(k)] + [m["created_at"] for m in args.get("messages", ())]
    if erased and min([entry.created_at, *times]) <= erased:
        raise Reject("forgotten")
    if not entry.scope.get("conversation_id"):
        return
    runs = await memory._read(
        "MATCH (c:Conversation {id:$id, userId:$user}) RETURN c.startedAt AS start",
        {"id": entry.scope["conversation_id"], "user": user})
    start = runs[0]["start"] if runs else None
    if start and min([entry.created_at, *times]) < start:
        raise Reject("invalid")


def _visible(space: str, principal: Principal, grants: tuple[Grant, ...]) -> bool:
    # A key can retain its user grant after losing access to workspace
    # content or the agent's own records. Never disclose those deletions.
    kind = (space or "").partition(":")[0]
    if space not in ("org:", "agent:" + principal.id) and kind not in ("user", "team"):
        return False
    return any(g.space in (space, kind + ":*") and
               (g.permission == "write" or (kind != "user" and g.permission == "read" and g.part is None)) for g in grants)


async def _deletion(memory: Memory, identifier: str, rev: str | None, principal: Principal,
                    grants: tuple[Grant, ...]) -> str | None:
    rows = await memory._read(
        "MATCH (t:Tombstone {identifier:$id}) WHERE t.rev IS NULL OR t.rev=$rev RETURN t.space AS space",
        {"id": identifier, "rev": rev})
    if rows:
        return "forgotten" if any(_visible(r["space"], principal, grants) for r in rows) else "unknown_identifier"
    return None


async def _references(memory: Memory, session, entry: JournalEntry, args: dict, principal: Principal,
                      grants: tuple[Grant, ...]) -> None:
    refs = entry.args.get("references", {})
    required = [*args.get("entities", []), *args.get("rules", []), *args.get("influenced", [])]
    required += [args[key] for key in ("precedent", "source_id", "target_id") if args.get(key)]
    if not set(required) <= refs.keys() or refs.keys() - set(required) - set(args.get("based_on", [])):
        raise Reject("invalid")
    if ids := set(args.get("based_on", ())) - refs.keys():
        # Messages, steps and tool calls do not have public memory ids.
        if await memory._read("UNWIND $ids AS id MATCH (s:Statement {id:id, space:$space}) RETURN s.id LIMIT 1",
                              {"ids": list(ids), "space": "user:" + entry.scope["user_id"]}):
            raise Reject("invalid")
    replacements = {}
    entities = {*args.get("entities", ()), *args.get("influenced", ())}
    entities.update(args[k] for k in ("source_id", "target_id") if args.get(k))
    for key, identifier in refs.items():
        gone = await _deletion(memory, identifier, None, principal, grants)
        if gone:
            raise Reject(gone)
        [result, *_] = await session.lookup(identifier)
        if key in entities:
            from neo4j_agent_memory.models import Entity

            item = result.item
            if not isinstance(item, Entity) or result.space != "org:":
                raise Reject("unknown_identifier")
            # New stores and upgraded stores use different internal UUID
            # domains. The public identifier still names the same memory.
            if key != item.id and not (item.key and key in {keys.derived_id(d, item.key) for d in ("entity", "entity-v2")}):
                raise Reject("unknown_identifier")
            replacements[key] = item.merged_into or item.id
        elif result.item.id != key or result.space != "user:" + entry.scope["user_id"]:
            raise Reject("unknown_identifier")
    for key in ("entities", "influenced"):
        if key in args:
            args[key] = list(dict.fromkeys(replacements.get(i, i) for i in args[key]))
    for key in ("source_id", "target_id"):
        if key in args:
            args[key] = replacements.get(args[key], args[key])


def _receipt(principal: Principal, entry: JournalEntry) -> dict:
    # No transcript, grant or agent-supplied property is retained in the receipt.
    digest = hashlib.sha256(dumps(entry.to_dict()).encode()).hexdigest()
    return {"id": "replay:" + keys.derived_id("entry", principal.id, entry.id), "digest": digest}


async def _seen(memory: Memory, receipt: dict) -> bool:
    rows = await memory._read("MATCH (m:PipelineMeta {id:$id, workspaceId:''}) RETURN m.digest AS digest",
                              {"id": receipt["id"]})
    if rows and rows[0]["digest"] != receipt["digest"]:
        raise Reject("invalid")
    return bool(rows)


def _receive(kind: str, previous: dict, entry: JournalEntry, stamp: dict, props: dict) -> list:
    """Use the receiver's replace/resolve path only, with its transactional check of every head."""
    revision = {k: props[k] for k in revisions._CONTENT[kind] if k in props}
    revision.update(**stamp, rev=entry.args["rev"], revAt=entry.created_at, parentRevs=entry.args["parentRevs"])
    heads = previous["heads"]
    query = revisions._write_revision(kind, replace=True, retiring=bool(heads))
    params = dict(identifier=entry.args["identifier"], previous=previous["rev"], heads=heads, retired=heads,
                  props=revision, conflict=None, kind=kind)
    label = "Statement" if kind in revisions._STATEMENTS else kind
    return [(query, params), _check_head(label, entry)]


def _check_head(label: str, entry: JournalEntry) -> tuple[str, dict]:
    # The receiving query deliberately writes no row if a peer won the
    # race. Abort before recording the receipt or replacing any links.
    query = (
        f"MATCH (n:{label} {{identifier:$identifier,rev:$rev}}) WITH count(n) AS n "
        "FOREACH (_ IN CASE WHEN n=1 THEN [] ELSE [1] END | CREATE (:PipelineMeta {id:'store',workspaceId:''}))"
    )
    return query, {"identifier": entry.args["identifier"], "rev": entry.args["rev"]}


def augment(memory: Memory, ops):
    """Attach a receipt to the same commit and keep client-minted memory ids, never its stamp."""
    pending = _PENDING.get()
    if pending is None or pending.memory is not memory:
        return ops
    entry = pending.entry
    before, after = [], []
    if entry.op in _WRITES_MEMORY:
        label, row = candidate(entry.op, ops)
        if not row:
            raise Reject("invalid")
        row.update(identifier=entry.args["identifier"], rev=entry.args["rev"])
        if pending.previous:
            if label == "Entity":
                previous = pending.previous
                aliases = previous["aliases"]
                if row["name"] not in (previous["name"], *(aliases or ())):
                    aliases = [*(aliases or ()), row["name"]]
                props = {"aliases": aliases}
                if row.get("description") is not None:
                    props["description"] = row["description"]
            else:
                props = row["props"]
            before = _receive(_KINDS[entry.op], pending.previous, entry, row["stamp"], props)
        after.append(_check_head(label, entry))
    pending.written = True
    added = [("CREATE (m:PipelineMeta {id:$id,workspaceId:'',digest:$digest})", pending.receipt)]
    return [*before, *ops, *after, *on_success(entry.op, ops, added)]


async def _revise_statement(memory, scope, entry, args, previous, receipt):
    """An explicit fact or preference has a create-only public id. Revisions use the receiving rule."""
    kind = _KINDS[entry.op]
    if kind == "Fact":
        subject, predicate, obj = args["subject"], args["predicate"], args["obj"]
        props = dict(subject=subject, predicate=predicate, object=obj,
                     text=f"{subject} {predicate.replace('_', ' ').lower()} {obj}")
    else:
        props = dict(preference=args["preference"], category=args["category"], text=args["preference"],
                     context=args.get("context"), kind="preference")
    stamp = keys.mint("explicit", scope=scope)["stamp"]
    ops = _receive(kind, previous, entry, stamp, props)
    async with memory._scoped_write(scope, entry.created_at) as commit:
        await commit([*ops, ("CREATE (:PipelineMeta {id:$id,workspaceId:'',digest:$digest})", receipt)])


async def _revision(memory: Memory, session, entry, args, identity: dict) -> tuple[str | None, dict | None]:
    """A remote push never enters the concurrent-head branch of the receiving rule."""
    from neo4j_agent_memory.schema.v2 import MEMORY_LABELS

    identifier = identity["identifier"]
    kind = _KINDS[entry.op]
    parents = set(identity["parentRevs"])
    try:
        heads = await session.lookup(identifier)
    except NotFoundError:
        if parents:
            raise Reject("unknown_identifier") from None
        # A hidden identifier cannot be reused under any other memory label.
        # Return no properties, including the identity of the owner.
        query = " UNION ALL ".join(
            f"MATCH (n:{label} {{identifier:$identifier}}) RETURN 1 AS held"
            for label in (*MEMORY_LABELS, "MemoryRevision"))
        if await memory._read(query, {"identifier": identifier}):
            return "duplicate", None
        if kind == "Entity":
            key = keys.entity_key(session._scope, args["entity_type"], args["name"], level="workspace")
            held = await memory._read("MATCH (e:Entity {key:$key}) RETURN 1 AS held", {"key": key})
        else:
            stmt = args["decision_id" if kind == "Decision" else "statement_id"]
            held = await memory._read("MATCH (s:Statement {id:$id}) RETURN 1 AS held", {"id": stmt})
        if held:
            raise Reject("conflict")
        return None, None
    head = heads[0]
    if type(head.item).__name__ != kind:
        raise Reject("conflict")
    if kind == "Entity":
        if head.space != "org:" or head.item.key != keys.entity_key(
                session._scope, args["entity_type"], args["name"], level="workspace"):
            raise Reject("conflict")
    else:
        expected = session._scope._statement_space(memory.config, args.get("level"), preference=kind == "Preference")
        if head.space != expected or head.item.id != args["decision_id" if kind == "Decision" else "statement_id"]:
            raise Reject("conflict")
    rows = await memory._read(revisions._read_history(kind), {"identifier": identifier})
    if not rows:
        raise Reject("unknown_identifier")
    row = rows[0]
    known = revisions._known(row, identity["rev"])
    if known == "held":
        return "duplicate", None
    if known == "stale":
        raise Reject("stale")
    if not {row["rev"], *row["heads"]} <= parents:
        raise Reject("conflict")
    if kind == "Entity":
        if head.item.merged_into:
            raise Reject("conflict")
        row.update(name=head.item.name, aliases=list(head.item.aliases))
    return None, row


async def _one(memory, principal, grants, entry, team_id):
    session, fn = _session(memory, entry, principal, grants, team_id)
    now = memory._now()
    args, identity = _arguments(entry, fn, now, memory.config.outbox)
    await _check_times(memory, entry, args, now)
    if not entry.op.startswith("runs."):
        _authorize(session._scope, memory.config, fn.__name__, args)
    receipt = _receipt(principal, entry)
    if entry.op == "forget_memory":
        if not isinstance(args["identifier"], str) or not args["identifier"]:
            raise Reject("invalid")
        if args.get("rev") is not None and (not isinstance(args["rev"], str) or not args["rev"]):
            raise Reject("invalid")
        forgetting.actor(session._scope, None, args["reason"])
        gone = await _deletion(memory, args["identifier"], args.get("rev"), principal, grants)
        if gone == "unknown_identifier":
            raise Reject(gone)
        if gone:
            rows = await memory._read(
                "MATCH (t:Tombstone {identifier:$id}) WHERE t.rev IS NULL OR t.rev=$rev RETURN t.space AS space",
                {"id": args["identifier"], "rev": args.get("rev")})
            for row in rows:
                if not _visible(row["space"], principal, grants):
                    continue
                if not _allows(session._context, "read", row["space"]):
                    raise Reject("unknown_identifier")
                check(session, "forget", row["space"])
            return "duplicate"
    if identity:
        for revision in (identity["rev"], *identity["parentRevs"]):
            gone = await _deletion(memory, identity["identifier"], revision, principal, grants)
            if gone == "unknown_identifier" and not identity["parentRevs"]:
                return "duplicate"
            if gone:
                raise Reject(gone)
    await _references(memory, session, entry, args, principal, grants)
    if await _seen(memory, receipt):
        return "duplicate"
    previous = None
    if identity:
        outcome, previous = await _revision(memory, session, entry, args, identity)
        if outcome:
            return outcome
    try:
        return await _dispatch(memory, session, fn, entry, args, previous, receipt)
    except Exception:
        # A failed head or receipt guard rolls back the whole transaction.
        # Re-evaluate against any winner before classifying the attempt. If
        # the evidence is unchanged, propagate the original driver failure.
        if not identity:
            raise
        for revision in (identity["rev"], *identity["parentRevs"]):
            gone = await _deletion(memory, identity["identifier"], revision, principal, grants)
            if gone:
                raise Reject(gone) from None
        outcome, _ = await _revision(memory, session, entry, args, identity)
        if outcome:
            return outcome
        raise


async def _dispatch(memory, session, fn, entry, args, previous, receipt):
    if previous and _KINDS[entry.op] in ("Fact", "Preference"):
        await _revise_statement(memory, session._scope, entry, args, previous, receipt)
        return "applied"
    receiving = _Receiving(memory, entry, receipt, previous)
    token = _PENDING.set(receiving)
    try:
        result = await fn(**args)
        return "duplicate" if result is False or not receiving.written else "applied"
    finally:
        _PENDING.reset(token)


async def replay(memory, principal, grants, entries, *, team_id=None):
    from neo4j_agent_memory.errors import ConfigError, QuotaError
    from neo4j_agent_memory.remote import Ack

    if memory.config.local.enabled or not memory.config.agents.enabled:
        raise ConfigError("replay requires a server with agents enabled")
    if not isinstance(principal, Principal) or principal.kind != "agent":
        raise VisibilityError("an authenticated agent is required")
    memory._writable()
    grants = tuple(grants)
    replies = []
    blocked = set()
    async with memory._serial("replay"):
        batch = [raw.to_dict() if isinstance(raw, JournalEntry) else raw for raw in entries]
        users = {g.space for g in grants if g.permission == "write"}
        traces = await _step_traces(memory, [
            row for row in batch if isinstance(row, dict) and isinstance(scope := row.get("scope"), dict)
            and not scope.keys() - _SCOPE_FIELDS and scope.get("agent_id") == principal.id
            and scope.get("team_id") in (None, team_id) and scope.get("workspace_id") is None
            and _space_id(scope.get("user_id")) and ("user:*" in users or "user:" + scope["user_id"] in users)
        ], principal.id)
        for data in batch:
            if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
                raise ValueError("a journal entry needs an id to acknowledge")
            # Even a malformed envelope can identify a dependent conversation.
            scope, args = data.get("scope"), data.get("args")
            dependencies = _dependencies(scope if isinstance(scope, dict) else {},
                                         args if isinstance(args, dict) else {}, traces)
            if dependencies & blocked:
                blocked.update(dependencies)
                replies.append(Ack(data["id"], "blocked", "blocked"))
                continue
            reason = None
            try:
                entry = JournalEntry.from_dict(data)
                result = await _one(memory, principal, grants, entry, team_id)
            except Reject as exc:
                reason = exc.args[0]
            except NotFoundError:
                reason = "unknown_identifier"
            except IdConflictError:
                reason = "conflict"
            except (ScopeError, VisibilityError, QuotaError):
                reason = "forbidden"
            except (TypeError, ValueError, KeyError, OverflowError, AttributeError):
                reason = "invalid"
            if reason:
                blocked.update(dependencies)
                replies.append(Ack(data["id"], "rejected", reason))
            else:
                replies.append(Ack(data["id"], result))
    return replies
