"""Server-side validation. A journal operation has no authority of its own."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable, Sequence
from uuid import UUID

from neo4j_agent_memory import forgetting, keys, revisions
from neo4j_agent_memory._slice_format import opaque_id
from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory.errors import IdConflictError, NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.journal import dumps
from neo4j_agent_memory._journal_dependencies import References, step_traces
from neo4j_agent_memory.remote import JournalOperation
from neo4j_agent_memory.schema.sync_records import REPLAY_RECEIPT
from neo4j_agent_memory.scope import Grant, Principal, SessionContext, _SessionScope, _literal_id
from neo4j_agent_memory.session import _authorize, _bind, _session_scope
from neo4j_agent_memory.spaces import _allows, _check_record, check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


class Reject(Exception):
    """Only these fixed reasons cross the wire. Never include an exception or a held item's text."""


_SCOPE_FIELDS = frozenset(("agent_id", "user_id", "conversation_id", "team_id", "workspace_id"))
_TIMES = ("created_at", "started_at", "completed_at")
_FORBIDDEN = frozenset(("origin", "space", "by", "scope", "session_id", "agent_id", "user_id",
                        "workspace_id", "team_id", *keys.STAMP_PROPERTIES))
_WRITES_MEMORY = frozenset(("long_term.add_fact", "long_term.add_preference", "long_term.add_entity",
                            "reasoning.record_decision"))
_KINDS = {"long_term.add_fact": "Fact", "long_term.add_preference": "Preference",
          "long_term.add_entity": "Entity", "reasoning.record_decision": "Decision"}


@dataclass
class _Receiving:
    memory: Memory
    entry: JournalOperation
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


@dataclass(frozen=True)
class _Field:
    test: Callable[[object], bool]
    optional: bool = False
    nullable: bool = False
    convert: Callable[[Any, datetime, Any], Any] | None = None


def _optional(field: _Field, *, nullable: bool = True) -> _Field:
    return replace(field, optional=True, nullable=nullable)


_TEXT = _Field(lambda v: isinstance(v, str))
_ID = _Field(_valid_id)
_ROLE = _Field(lambda v: v in ("user", "assistant", "tool"))
_TIME = replace(_TEXT, convert=_time)
_MAP = _Field(lambda v: isinstance(v, dict))
_JSON = _Field(lambda v: True)
_INTEGER = _Field(lambda v: type(v) is int and -(2**63) <= v < 2**63)
_BOOL = _Field(lambda v: type(v) is bool)
_STRINGS = _optional(_Field(lambda v: isinstance(v, (list, tuple)) and all(
    isinstance(i, str) and i for i in v)), nullable=False)
_TEXT_OR_NONE = _optional(_TEXT)
_ID_OR_NONE = _optional(_ID)
def _messages(value: Sequence, now: datetime, settings) -> list[dict]:
    return [_decode(message, _MESSAGE, now, settings) for message in value]


def _properties(value: dict, now: datetime, settings) -> dict:
    reserved = {"journalId", "syncState", "priorSpace", "sliceId", "pulledAt", "pendingLinks",
                "curated", "promotedFrom", "identifier", "rev", "parentRevs"}
    if value.keys() & (_FORBIDDEN | reserved | keys.RESERVED_RELATIONSHIP_PROPERTIES):
        raise Reject("invalid")
    for item in value.values():
        if item is None:
            continue
        values = item if isinstance(item, list) else [item]
        if (not all(type(v) in (str, float, int, bool) for v in values)
                or any(type(v) is int and not -(2**63) <= v < 2**63 for v in values)
                or len({type(v) for v in values}) > 1):
            raise Reject("invalid")
    return value


_MESSAGE_OPTIONS = dict(metadata=_optional(_MAP), token_count=_optional(_INTEGER), after_step_id=_ID_OR_NONE)
_MESSAGE = dict(role=_ROLE, content=_TEXT, created_at=_TIME, id=_ID, **_MESSAGE_OPTIONS)
_MESSAGES = dict(messages=_Field(lambda v: isinstance(v, (list, tuple)) and bool(v), convert=_messages))
_STATEMENT = dict(statement_id=_ID, level=_TEXT_OR_NONE)
_WIRE = {
    "forget": dict(reason=_optional(_TEXT, nullable=False)),
    "forget_memory": dict(identifier=_ID, reason=_TEXT, rev=_ID_OR_NONE),
    "short_term.delete_message": dict(message_id=_ID, reason=_optional(_TEXT, nullable=False)),
    "short_term.add_message": dict(role=_ROLE, content=_TEXT, message_id=_ID, created_at=_TIME, **_MESSAGE_OPTIONS),
    "short_term.add_messages": _MESSAGES,
    "remember": _MESSAGES,
    "long_term.add_entity": dict(name=_TEXT, entity_type=_TEXT, description=_TEXT_OR_NONE),
    "long_term.add_fact": dict(subject=_TEXT, predicate=_TEXT, obj=_TEXT, **_STATEMENT),
    "long_term.add_preference": dict(category=_TEXT, preference=_TEXT, context=_TEXT_OR_NONE, **_STATEMENT),
    "long_term.add_relationship": dict(source_id=_ID, target_id=_ID, relationship_type=_TEXT, properties=_optional(replace(_MAP, convert=_properties))),
    "reasoning.start_trace": dict(task=_TEXT, trace_id=_ID, started_at=_TIME),
    "reasoning.add_step": dict(trace_id=_ID, thought=_TEXT_OR_NONE, action=_TEXT_OR_NONE,
                               observation=_TEXT_OR_NONE, step_id=_ID, created_at=_TIME, influenced=_STRINGS),
    "reasoning.complete_trace": dict(trace_id=_ID, outcome=_TEXT_OR_NONE, success=_optional(_BOOL), completed_at=_TIME),
    "reasoning.record_tool_call": dict(step_id=_ID, tool_name=_TEXT, arguments=_JSON, result=_optional(_JSON),
                                      status=_optional(_TEXT, nullable=False), duration_ms=_optional(_INTEGER),
                                      error=_TEXT_OR_NONE, tool_call_id=_ID, created_at=_TIME),
    "reasoning.record_decision": dict(chosen=_TEXT, alternatives=_STRINGS, reason=_TEXT_OR_NONE, text=_TEXT_OR_NONE,
                                      outcome=_TEXT_OR_NONE, based_on=_STRINGS, entities=_STRINGS, rules=_STRINGS,
                                      precedent=_ID_OR_NONE, trace_id=_ID_OR_NONE, decision_id=_ID, level=_TEXT_OR_NONE),
    "runs.start": dict(task=_TEXT_OR_NONE, kind=_TEXT_OR_NONE, subject=_TEXT_OR_NONE, started_at=_TIME),
    "runs.complete": dict(task=_TEXT_OR_NONE, outcome=_TEXT_OR_NONE, success=_optional(_BOOL),
                          started_at=_optional(_TIME), completed_at=_TIME),
}


def _decode(data, fields, now: datetime, settings) -> dict:
    if not isinstance(data, dict) or data.keys() - fields.keys():
        raise Reject("invalid")
    decoded = {}
    for name, field in fields.items():
        if name not in data:
            if field.optional:
                continue
            raise Reject("invalid")
        value = data[name]
        if value is None and field.nullable:
            decoded[name] = None
        elif not field.test(value):
            raise Reject("invalid")
        else:
            decoded[name] = field.convert(value, now, settings) if field.convert else value
    return decoded


def _arguments(entry: JournalOperation, now: datetime, settings) -> tuple[dict, dict]:
    args = dict(entry.args)
    if args.keys() & _FORBIDDEN:
        raise Reject("invalid")
    if args.get("level") in ("team", "workspace"):
        raise Reject("forbidden")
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
    return _decode(args, _WIRE[entry.op], now, settings), identity


@dataclass(frozen=True)
class _ReplaySession:
    scope: _SessionScope
    lookup: Callable


def _write_scope(memory: Memory, data: dict, principal: Principal, grants: tuple[Grant, ...],
                 team_id: str | None) -> _SessionScope:
    supplied = data.get("scope")
    if not isinstance(supplied, dict) or supplied.keys() - _SCOPE_FIELDS:
        raise Reject("invalid")
    for field in ("user_id", "agent_id", "team_id"):
        _literal_id(supplied.get(field))
    if (not opaque_id(supplied.get("user_id")) or supplied.get("agent_id") != principal.id
            or supplied.get("team_id") not in (None, team_id) or supplied.get("workspace_id") is not None):
        raise Reject("forbidden")
    conversation = supplied.get("conversation_id")
    if conversation is not None and not _valid_id(conversation):
        raise Reject("invalid")
    context = SessionContext(conversation or data["id"], supplied["user_id"], principal.id, memory.origin,
                             principal, grants=grants, team_id=team_id)
    check(context, "write", "user:" + context.user_id)
    return _session_scope(memory, context, conversation)


@dataclass(frozen=True, slots=True)
class _Admitted:
    scope: _SessionScope


@dataclass(frozen=True, slots=True)
class _Refused:
    reason: str


@dataclass(frozen=True, slots=True)
class _AuthorizedEntry:
    id: str
    decoded: JournalOperation | None
    references: References
    admission: _Admitted | _Refused


def _session(memory: Memory, entry: JournalOperation, admission: _Admitted | _Refused):
    if entry.op not in _WIRE:
        raise Reject("forbidden" if entry.op.startswith(("verdicts.", "review.", "curation.")) else "invalid")
    if isinstance(admission, _Refused):
        raise Reject(admission.reason)
    scope = admission.scope
    if entry.op == "forget" and scope.conversation_id is None:
        raise Reject("forbidden")
    namespace, _, name = entry.op.rpartition(".")
    target = getattr(memory, namespace) if namespace else memory
    fn = _bind(getattr(target, name), scope, memory, workbench=namespace == "runs")
    return _ReplaySession(scope, _bind(memory.lookup, scope, memory)), fn


async def _check_times(memory: Memory, entry: JournalOperation, args: dict, now: datetime) -> None:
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


async def _references(memory: Memory, session, entry: JournalOperation, args: dict, principal: Principal,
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


def _receipt(principal: Principal, entry: JournalOperation) -> dict:
    # No transcript, grant or agent-supplied property is retained in the receipt.
    digest = hashlib.sha256(dumps(entry.to_dict()).encode()).hexdigest()
    return {"id": REPLAY_RECEIPT.key(keys.derived_id("entry", principal.id, entry.id)),
            **REPLAY_RECEIPT.properties({"digest": digest})}


async def _seen(memory: Memory, receipt: dict) -> bool:
    rows = await memory._read("MATCH (m:PipelineMeta {id:$id, workspaceId:''}) RETURN m.digest AS digest",
                              {"id": receipt["id"]})
    if rows and rows[0]["digest"] != receipt["digest"]:
        raise Reject("invalid")
    return bool(rows)


def _receive(kind: str, previous: dict, entry: JournalOperation, stamp: dict, props: dict) -> list:
    """Use the receiver's replace/resolve path only, with its transactional check of every head."""
    revision = {k: props[k] for k in revisions._CONTENT[kind] if k in props}
    revision.update(**stamp, rev=entry.args["rev"], revAt=entry.created_at, parentRevs=entry.args["parentRevs"])
    heads = previous["heads"]
    query = revisions._write_revision(kind, replace=True, retiring=bool(heads))
    params = dict(identifier=entry.args["identifier"], previous=previous["rev"], heads=heads, retired=heads,
                  props=revision, conflict=None, kind=kind)
    label = "Statement" if kind in revisions._STATEMENTS else kind
    return [(query, params), _check_head(label, entry)]


def _check_head(label: str, entry: JournalOperation) -> tuple[str, dict]:
    # The receiving query deliberately writes no row if a peer won the
    # race. Abort before recording the receipt or replacing any links.
    query = (
        f"MATCH (n:{label} {{identifier:$identifier,rev:$rev}}) WITH count(n) AS n "
        "FOREACH (_ IN CASE WHEN n=1 THEN [] ELSE [1] END | CREATE (:PipelineMeta {id:'store',workspaceId:''}))"
    )
    return query, {"identifier": entry.args["identifier"], "rev": entry.args["rev"]}


def augment(memory: Memory, ops, effects: WriteEffects | None):
    """Attach a receipt to the same commit and keep client-minted memory ids, never its stamp."""
    pending = _PENDING.get()
    if pending is None or pending.memory is not memory:
        return ops
    entry = pending.entry
    before, after = [], []
    effects = effects or WriteEffects()
    if entry.op in _WRITES_MEMORY:
        effect = effects.revision
        if effect is None or effect.kind != _KINDS[entry.op]:
            raise Reject("invalid")
        if pending.previous:
            before = _receive(effect.kind, pending.previous, entry, effect.stamp, revisions.edit_content(effect, pending.previous))
        after.append(_check_head(effect.label, entry))
    pending.written = True
    added = [("CREATE (m:PipelineMeta {id:$id,workspaceId:'',digest:$digest})", pending.receipt)]
    return [*before, *ops, *after, *effects.on_success(added)]


async def _revise_statement(memory, scope, entry, args, previous, receipt):
    """An explicit fact or preference has a create-only public id. Revisions use the receiving rule."""
    kind = _KINDS[entry.op]
    from neo4j_agent_memory.namespaces.long_term import fact_content, preference_content

    if kind == "Fact":
        props = fact_content(args["subject"], args["predicate"], args["obj"])
    else:
        props = preference_content(args["category"], args["preference"], args.get("context"))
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
    scope = session.scope
    if kind == "Entity":
        label, field = "Entity", "key"
        key = keys.entity_key(scope, args["entity_type"], args["name"], level="workspace")
        space = "org:"
    else:
        label, field = "Statement", "id"
        key = args["decision_id" if kind == "Decision" else "statement_id"]
        space = scope._statement_space(memory.config, args.get("level"), preference=kind == "Preference")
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
        held = await memory._read(f"MATCH (n:{label} {{{field}:$key}}) RETURN 1 AS held", {"key": key})
        if held:
            raise Reject("conflict")
        return None, None
    head = heads[0]
    if type(head.item).__name__ != kind or head.space != space or getattr(head.item, field) != key:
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


async def _one(memory, principal, grants, entry, admission):
    session, fn = _session(memory, entry, admission)
    now = memory._now()
    args, identity = _arguments(entry, now, memory.config.outbox)
    await _check_times(memory, entry, args, now)
    if not entry.op.startswith("runs."):
        _authorize(session.scope, memory.config, fn.__name__, args)
    receipt = _receipt(principal, entry)
    if entry.op == "forget_memory":
        if not isinstance(args["identifier"], str) or not args["identifier"]:
            raise Reject("invalid")
        if args.get("rev") is not None and (not isinstance(args["rev"], str) or not args["rev"]):
            raise Reject("invalid")
        forgetting.actor(session.scope, None, args["reason"])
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
                if not _allows(session.scope._session, "read", row["space"]):
                    raise Reject("unknown_identifier")
                _check_record(session.scope, "forget", row["space"])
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
        await _revise_statement(memory, session.scope, entry, args, previous, receipt)
        return "applied"
    receiving = _Receiving(memory, entry, receipt, previous)
    token = _PENDING.set(receiving)
    identity = ((memory, _KINDS[entry.op], entry.args["identifier"], entry.args["rev"])
                if entry.op in _WRITES_MEMORY else None)
    identity_token = revisions.receiving_identity.set(identity)
    try:
        result = await fn(**args)
        return "duplicate" if result is False or not receiving.written else "applied"
    finally:
        revisions.receiving_identity.reset(identity_token)
        _PENDING.reset(token)


def _envelope(raw):
    data = raw.to_dict() if isinstance(raw, JournalOperation) else raw
    try:
        return data, JournalOperation.from_dict(data)
    except (TypeError, ValueError, KeyError, OverflowError):
        return data, None


@dataclass(frozen=True)
class PreparedBatch:
    items: tuple[tuple[Any, JournalOperation | None], ...]
    users: tuple[str, ...]


def prepare_batch(entries: Sequence) -> PreparedBatch:
    items = tuple(_envelope(raw) for raw in entries)
    users = {user for _, entry in items if entry is not None
             and isinstance(user := entry.scope.get("user_id"), str) and user}
    return PreparedBatch(items, tuple(sorted(users)))


def _admitted_scope(memory, data, principal, grants, team_id) -> _Admitted | _Refused:
    try:
        return _Admitted(_write_scope(memory, data, principal, grants, team_id))
    except Reject as error:
        return _Refused(error.args[0])
    except (ScopeError, VisibilityError):
        return _Refused("forbidden")
    except (ValueError, TypeError, KeyError):
        return _Refused("invalid")


async def replay(memory, principal, grants, entries: Sequence | PreparedBatch, *, team_id=None):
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
    batch = entries if isinstance(entries, PreparedBatch) else prepare_batch(entries)
    async with memory._serial("replay"):
        authorized = []
        for data, entry in batch.items:
            if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
                raise ValueError("a journal entry needs an id to acknowledge")
            authorized.append(_AuthorizedEntry(data["id"], entry, References.from_envelope(data),
                                               _admitted_scope(memory, data, principal, grants, team_id)))
        traces = await step_traces(memory, [
            item.references for item in authorized if isinstance(item.admission, _Admitted)
        ], principal.id)
        for item in authorized:
            dependencies = item.references.keys(traces)
            reason = None
            if dependencies & blocked:
                blocked.update(dependencies)
                replies.append(Ack(item.id, "blocked", "blocked"))
                continue
            try:
                if item.decoded is None:
                    raise Reject("invalid")
                result = await _one(memory, principal, grants, item.decoded, item.admission)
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
                replies.append(Ack(item.id, "rejected", reason))
            else:
                replies.append(Ack(item.id, result))
    return replies
