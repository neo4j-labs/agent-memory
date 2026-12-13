"""Server-side validation. A journal operation has no authority of its own."""

from __future__ import annotations

import hashlib
import inspect
from contextvars import ContextVar
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

from neo4j_agent_memory import forgetting, keys, revisions
from neo4j_agent_memory.errors import IdConflictError, NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.journal import ALLOWED, _GENERATED, _MANY, _TIMES, candidate, dumps, on_success
from neo4j_agent_memory.outbox import JournalEntry
from neo4j_agent_memory.scope import Grant, Principal, SessionContext
from neo4j_agent_memory.spaces import check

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
_PENDING: ContextVar[tuple[Memory, JournalEntry, dict] | None] = ContextVar("receiving", default=None)


def _time(value: str, now: datetime, settings) -> datetime:
    time = datetime.fromisoformat(value)
    if (time.utcoffset() is None or time < now - timedelta(days=settings.max_age_days)
            or time > now + timedelta(seconds=settings.max_skew_seconds)):
        raise Reject("invalid")
    return time


def _message(data: dict, now: datetime, settings) -> dict:
    if (not isinstance(data, dict) or data.keys() - _MESSAGE_FIELDS
            or data.get("role") not in ("user", "assistant", "tool") or not data.get("id")):
        raise Reject("invalid")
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
        if (identity and not args.get(identity)) or (time and not args.get(time)):
            raise Reject("invalid")
    for name in args.keys() & _TIMES:
        if args[name] is not None:
            args[name] = _time(args[name], now, settings)
    if "properties" in args and args["properties"] is not None:
        if args["properties"].keys() & (_FORBIDDEN | {"journalId", "syncState", "priorSpace"}):
            raise Reject("invalid")
    identity = {}
    if entry.op in _WRITES_MEMORY:
        value = args.pop("identifier")
        rev, parents = args.pop("rev"), args.pop("parentRevs")
        if (str(UUID(value)) != value or not isinstance(rev, str) or not rev or not isinstance(parents, list)
                or rev in parents or len(set(parents)) != len(parents) or not all(isinstance(i, str) and i for i in parents)):
            raise Reject("invalid")
        identity = dict(identifier=value, rev=rev, parentRevs=parents)
    if "references" in args and entry.op not in ("reasoning.record_decision", "reasoning.add_step", "long_term.add_relationship"):
        raise Reject("invalid")
    refs = args.pop("references", {})
    if not isinstance(refs, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in refs.items()):
        raise Reject("invalid")
    inspect.signature(fn).bind(**args)
    return args, identity


def _session(memory: Memory, entry: JournalEntry, principal: Principal, grants: tuple[Grant, ...],
             team_id: str | None):
    if entry.op not in ALLOWED:
        raise Reject("forbidden" if entry.op.startswith(("verdicts.", "review.", "curation.")) else "invalid")
    s = entry.scope
    if s.keys() - _SCOPE_FIELDS:
        raise Reject("invalid")
    if (not s.get("user_id") or s.get("agent_id") != principal.id
            or s.get("team_id") not in (None, team_id)):
        raise Reject("forbidden")
    if not s.get("conversation_id") or s.get("workspace_id") is not None:
        raise Reject("forbidden")
    context = SessionContext(s["conversation_id"], s["user_id"], principal.id, memory.origin, principal,
                             grants=grants, team_id=team_id)
    check(context, "write", "user:" + context.user_id)
    session = memory.session(context)
    fn = session
    for part in entry.op.split("."):
        fn = getattr(fn, part)
    return session, fn


async def _check_times(memory: Memory, entry: JournalEntry, args: dict, now: datetime) -> None:
    _time(entry.created_at.isoformat(), now, memory.config.outbox)
    user = entry.scope["user_id"]
    erased = (await forgetting.erasures(memory, [user])).get(user)
    times = [args[k] for k in _TIMES if args.get(k)] + [m["created_at"] for m in args.get("messages", ())]
    if erased and min([entry.created_at, *times]) <= erased:
        raise Reject("forgotten")
    runs = await memory._read(
        "MATCH (c:Conversation {id:$id, userId:$user}) RETURN c.startedAt AS start",
        {"id": entry.scope["conversation_id"], "user": user})
    start = runs[0]["start"] if runs else None
    if start and min([entry.created_at, *times]) < start:
        raise Reject("invalid")


def _visible(space: str, principal: Principal, grants: tuple[Grant, ...]) -> bool:
    kind = space.partition(":")[0]
    if kind not in ("user", "team") and space not in ("org:", "agent:" + principal.id):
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
    replacements = {}
    for key, identifier in refs.items():
        gone = await _deletion(memory, identifier, None, principal, grants)
        if gone:
            raise Reject(gone)
        [result, *_] = await session.lookup(identifier)
        if result.item.id != key:
            raise Reject("unknown_identifier")
        if result.item.__class__.__name__ == "Entity" and result.item.merged_into:
            replacements[key] = result.item.merged_into
    for key in ("entities", "influenced"):
        if key in args:
            args[key] = [replacements.get(i, i) for i in args[key]]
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


def augment(memory: Memory, ops):
    """Attach a receipt to the same commit and keep client-minted memory ids, never its stamp."""
    pending = _PENDING.get()
    if pending is None or pending[0] is not memory:
        return ops
    _, entry, receipt = pending
    if entry.op in _WRITES_MEMORY:
        _, row = candidate(entry.op, ops)
        if not row:
            raise Reject("invalid")
        row["identifier"] = entry.args["identifier"]
        row["rev"] = entry.args["rev"]
    added = [("CREATE (m:PipelineMeta {id:$id,workspaceId:'',digest:$digest})", receipt)]
    return [*ops, *on_success(entry.op, ops, added)]


async def _revision(memory: Memory, session, identity: dict) -> str | None:
    """A remote push never enters the concurrent-head branch of the receiving rule."""
    identifier = identity["identifier"]
    try:
        heads = await session.lookup(identifier)
    except NotFoundError:
        if identity["parentRevs"]:
            raise Reject("unknown_identifier") from None
        return None
    if any(h.rev == identity["rev"] for h in heads):
        return "duplicate"
    kind = type(heads[0].item).__name__
    [row] = await memory._read(revisions._read_history(kind), {"identifier": identifier})
    known = revisions._known(row, identity["rev"])
    if known == "held":
        return "duplicate"
    if known == "stale":
        raise Reject("stale")
    if len(heads) != 1 or heads[0].rev not in identity["parentRevs"]:
        raise Reject("conflict")
    return None


async def _one(memory, principal, grants, entry, team_id):
    session, fn = _session(memory, entry, principal, grants, team_id)
    now = memory._now()
    args, identity = _arguments(entry, fn, now, memory.config.outbox)
    await _check_times(memory, entry, args, now)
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
            # A repeated forget is still subject to current authorization.
            rows = await memory._read(
                "MATCH (t:Tombstone {identifier:$id}) WHERE t.rev IS NULL OR t.rev=$rev RETURN t.space AS space",
                {"id": args["identifier"], "rev": args.get("rev")})
            for row in rows:
                if not _visible(row["space"], principal, grants):
                    continue
                check(session, "read", row["space"])
                check(session, "forget", row["space"])
            return "duplicate"
    if identity:
        gone = await _deletion(memory, identity["identifier"], identity["rev"], principal, grants)
        if gone:
            raise Reject(gone)
    if entry.op in ("short_term.delete_message", "forget"):
        check(session, "forget", "user:" + entry.scope["user_id"])
    if args.get("level") == "agent":
        check(session, "write", "agent:" + principal.id)
    await _references(memory, session, entry, args, principal, grants)
    if await _seen(memory, receipt):
        return "duplicate"
    if identity:
        # Admission for edits/creates also requires the destination's level policy.
        outcome = await _revision(memory, session, identity)
        if outcome:
            return outcome
        raise Reject("forbidden")
    if entry.op in ("long_term.add_relationship",):
        raise Reject("forbidden")
    token = _PENDING.set((memory, entry, receipt))
    try:
        result = await fn(**args)
        return "duplicate" if result is False else "applied"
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
        for raw in entries:
            data = raw.to_dict() if isinstance(raw, JournalEntry) else raw
            if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
                raise ValueError("a journal entry needs an id to acknowledge")
            # Even a malformed envelope can identify a dependent conversation.
            scope = data.get("scope")
            conversation = scope.get("conversation_id") if isinstance(scope, dict) else None
            key = conversation if isinstance(conversation, str) and conversation else None
            if key is not None and key in blocked:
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
                if key is not None:
                    blocked.add(key)
                replies.append(Ack(data["id"], "rejected", reason))
            else:
                replies.append(Ack(data["id"], result))
    return replies

