"""What the memory API returns, and the mapping to stored names.

Python names are snake_case. Stored property names are NAMS's camelCase, and a
few differ in meaning as well as case (a step's `thought` is NAMS's
`reasoning`). Rows come back from the query module under stored names; each
model's `from_row` is the one place that maps them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from datetime import datetime
from enum import StrEnum
from typing import Any, Mapping, Sequence


def camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.title() for part in rest)


def _from_row(cls: type, row: Mapping[str, Any], renames: Mapping[str, str] = {}, **extra: Any) -> Any:
    values = {}
    for f in fields(cls):
        if f.name in extra:
            values[f.name] = extra[f.name]
            continue
        stored = renames.get(f.name, camel(f.name))
        if stored not in row:
            # A missing column is a query that does not return it, never a default.
            raise KeyError(f"{cls.__name__}.{f.name}: the row has no {stored!r} column (it has {sorted(row)})")
        values[f.name] = row[stored]
    return cls(**values)


def encode_json(value: Any) -> str | None:
    """Maps and lists are stored as JSON strings, as NAMS stores metadata."""
    return None if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)


def decode_metadata(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ValueError(f"stored metadata is not a JSON object: {value!r}")
    return decoded


# `ToolCall.payloadFormat` on the tool calls the core writes: their input and
# output are JSON text. NAMS's OTel ingest stores raw strings with no marker.
PAYLOAD_JSON = "json"


def _decode_payload(value: Any, payload_format: Any) -> Any:
    """Decode the core's JSON payloads; return anything else (NAMS's raw strings) unchanged."""
    if payload_format == PAYLOAD_JSON and isinstance(value, str):
        return json.loads(value)
    return value


@dataclass(frozen=True, slots=True)
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)
    index: int | None = None
    user_id: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Message:
        return _from_row(cls, row, metadata=decode_metadata(row.get("metadata")))


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    created_at: datetime
    session_id: str | None = None
    user_id: str | None = None
    title: str | None = None
    updated_at: datetime | None = None
    message_count: int = 0
    messages: tuple[Message, ...] = ()
    # ADR 0147: the outcome a model judged for the conversation (the outcome stage, ADR 0144): the
    # verdict ("succeeded", "failed" or "cannot_tell"), the score from 0 to 1, the one-sentence reason,
    # when, the model and prompt that judged it, and how many messages (of `outcome.roles`) it read.
    # All None when it was not judged, when the judged part of the conversation has changed since (a
    # message removed or replaced), or when the reading Memory has `outcome.conversations` off: then
    # nothing is read for them, so a reader with the default configuration gets None even where
    # another process judged the conversation. Messages added after the judgement do not make it
    # stale until the growth rule (`outcome.rejudge_growth`) has it judged again, so a verdict can be
    # shown that later messages contradict: `judged_at` and `judged_message_count` against
    # `message_count` say how old it is.
    judged_verdict: str | None = None
    judged_score: float | None = None
    judged_reason: str | None = None
    judged_at: datetime | None = None
    judged_model: str | None = None
    judged_prompt: str | None = None
    judged_message_count: int | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any], messages: tuple[Message, ...] = (),
                 judgement: Mapping[str, Any] | None = None) -> Conversation:
        """`judgement`: a current row of `queries.CONVERSATION_JUDGEMENTS`, or None."""
        judged = judgement or {}
        return _from_row(cls, row, messages=messages, judged_verdict=judged.get("verdict"),
                         judged_score=judged.get("score"), judged_reason=judged.get("reason"),
                         judged_at=judged.get("judgedAt"), judged_model=judged.get("model"),
                         judged_prompt=judged.get("prompt"), judged_message_count=judged.get("messageCount"))


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    name: str
    type: str
    created_at: datetime
    description: str | None = None
    canonical_name: str | None = None
    aliases: tuple[str, ...] = ()
    key: str | None = None
    user_id: str | None = None
    updated_at: datetime | None = None
    merged_into: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Entity:
        return _from_row(cls, row, aliases=tuple(row.get("aliases") or ()))


@dataclass(frozen=True, slots=True)
class Relationship:
    id: str
    source_id: str
    target_id: str
    type: str  # the stored relationship type, RELATED_TO for the fallback
    predicate: str | None = None  # the caller's name when the fallback was used
    properties: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """The relationship as the caller named it: the type, or the fallback's predicate."""
        return self.predicate.upper() if self.predicate else self.type


@dataclass(frozen=True, slots=True)
class Fact:
    id: str
    subject: str
    predicate: str
    object: str
    text: str
    said_at: datetime
    user_id: str | None = None
    conversation_id: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Fact:
        return _from_row(cls, row)


@dataclass(frozen=True, slots=True)
class Preference:
    id: str
    category: str
    preference: str
    said_at: datetime
    context: str | None = None
    kind: str = "preference"
    user_id: str | None = None
    conversation_id: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Preference:
        return _from_row(cls, row)


@dataclass(frozen=True, slots=True)
class Decision:
    """A decision (ADR 0098): what was chosen over what, why, and what it rested on.

    Read through the same row whether `record_decision`, distillation, `learn` or NAMS
    wrote it; a stored value that is missing comes back as None. `precedent_ids` lists
    the explicit precedent first, then 'similar' ones by score, then by id."""

    id: str
    text: str
    chosen: str
    alternatives: tuple[str, ...]
    said_at: datetime
    reason: str | None = None
    outcome: str | None = None
    status: str | None = None
    conversation_id: str | None = None
    user_id: str | None = None
    trace_id: str | None = None
    origin: str | None = None
    precedent_ids: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: Mapping[str, Any], links: Sequence[Mapping[str, Any]] = ()) -> Decision:
        """`row` with the stored names; `links`: the decision's HAS_PRECEDENT and
        GOVERNED_BY edges as rows with `type`, `targetId`, `method` and `score`."""
        precedents = [link for link in links if link.get("type") == "HAS_PRECEDENT"]
        precedents.sort(key=lambda link: (link.get("method") != "explicit",
                                          -(link["score"] if isinstance(link.get("score"), (int, float)) else 0.0),
                                          link["targetId"]))
        rules = sorted({link["targetId"] for link in links if link.get("type") == "GOVERNED_BY"})
        return cls(
            id=row["id"], text=row.get("text"), chosen=row.get("chosen"),
            alternatives=tuple(row.get("alternatives") or ()), said_at=row.get("saidAt"),
            reason=row.get("reason"), outcome=row.get("outcome"), status=row.get("status"),
            conversation_id=row.get("conversationId"), user_id=row.get("userId"), trace_id=row.get("traceId"),
            origin=row.get("origin"), precedent_ids=tuple(dict.fromkeys(link["targetId"] for link in precedents)),
            rule_ids=tuple(rules),
        )


class ToolCallStatus(StrEnum):
    """How a recorded tool call ended; stored as its value."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILURE = "failure"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


# The six values, as a set of strings: what `neo4j_agent_memory.memory` has always exported.
TOOL_CALL_STATUSES = frozenset(status.value for status in ToolCallStatus)


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    step_id: str
    tool_name: str
    status: str
    created_at: datetime
    arguments: Any = None
    result: Any = None
    duration_ms: int | None = None
    error: str | None = None

    STORED = {"arguments": "input", "result": "output"}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> ToolCall:
        return _from_row(
            cls,
            row,
            cls.STORED,
            arguments=_decode_payload(row["input"], row["payloadFormat"]),
            result=_decode_payload(row["output"], row["payloadFormat"]),
        )


@dataclass(frozen=True, slots=True)
class Step:
    id: str
    trace_id: str
    step_number: int
    created_at: datetime
    thought: str | None = None
    action: str | None = None
    observation: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    STORED = {"thought": "reasoning", "action": "actionTaken", "observation": "result"}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Step:
        calls = tuple(ToolCall.from_row(call) for call in row.get("toolCalls") or ())
        return _from_row(cls, row, cls.STORED, tool_calls=calls)


@dataclass(frozen=True, slots=True)
class Trace:
    id: str
    conversation_id: str
    task: str
    started_at: datetime
    session_id: str | None = None
    user_id: str | None = None
    outcome: str | None = None
    success: bool | None = None
    completed_at: datetime | None = None
    steps: tuple[Step, ...] = ()

    @classmethod
    def from_row(cls, row: Mapping[str, Any], steps: tuple[Step, ...] = ()) -> Trace:
        return _from_row(cls, row, steps=steps)


@dataclass(frozen=True, slots=True)
class ToolStats:
    name: str
    total_calls: int
    successful_calls: int
    failed_calls: int  # failure, error and timeout, as NAMS counts them
    success_rate: float
    avg_duration_ms: float | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> ToolStats:
        total = row["totalCalls"]
        return _from_row(cls, row, success_rate=row["successfulCalls"] / total if total else 0.0)


# --- Search --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hit:
    """One search result. `scores` has one entry per leg that found it: a vector leg's
    cosine similarity, and a fulltext leg's reciprocal rank (1 for the leg's first row, 1/2
    for its second, ...), never the engine's raw score."""

    kind: str
    id: str
    item: Message | Fact | Preference | Decision | Entity | Trace
    scores: dict[str, float]

    @property
    def legs(self) -> tuple[str, ...]:
        return tuple(self.scores)


class _LegStatus(StrEnum):
    """What a leg did, as `LegReport.status` reports it."""

    RAN = "ran"
    SKIPPED = "skipped"
    OFF = "off"


@dataclass(frozen=True)
class _LegState:
    """A leg's state, kept in one place while it is decided: what the leg did, and the readable
    notes its caller gave. `crowded` and `cut` mark the notes that are for the application only
    (`search.shown_reason`); a leg that carries either shows no note at all. `LegReport` keeps
    the state projected onto its public fields; the library's own reports are built from a
    `_LegState` by `_leg_report`."""

    status: _LegStatus
    notes: tuple[str, ...] = ()
    crowded: bool = False
    cut: bool = False

    @property
    def reason(self) -> str | None:
        """The notes, joined for the report's `reason`."""
        return "; ".join(self.notes) or None

    @property
    def shown(self) -> str | None:
        """The reason as it may be shown to a model or an end user."""
        return None if self.crowded or self.cut else self.reason


def _leg_report(kind: str, leg: str, state: _LegState, hits: int = 0, thresholded: int = 0) -> LegReport:
    """A `_LegState` as the `LegReport` the caller reads (the same public fields, in the same
    order, that `LegReport(...)` constructs)."""
    report = LegReport(kind, leg, state.status.value, hits, state.reason, thresholded, state.crowded, state.cut)
    object.__setattr__(report, "_shown", state.shown)
    return report


@dataclass(frozen=True)
class LegReport:
    """What one leg did for one kind: `ran`, `skipped` (could not run, with the
    reason) or `off` (switched off in the configuration). `thresholded` counts
    the vector hits the threshold removed, which no other leg returns either.
    `crowded` marks a fulltext leg that ran but may have missed the scope's own
    matches: it kept fewer than `k` rows from a full page of the index, which
    other users' or conversations' rows can fill; its `reason` says so.
    `cut` marks a fulltext leg whose query was cut to the most terms its index
    accepts on the store's engine; its `reason` says to how many."""

    kind: str
    leg: str
    status: str
    hits: int = 0
    reason: str | None = None
    thresholded: int = 0
    crowded: bool = False
    cut: bool = False

    def __post_init__(self) -> None:
        # A report built directly (`LegReport(...)`, as the tests and the other readers do) shows
        # its reason by the same rule `_LegState.shown` follows.
        object.__setattr__(self, "_shown", None if self.crowded or self.cut else self.reason)


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: tuple[Hit, ...]
    legs: tuple[LegReport, ...]

    def items(self) -> list[Any]:
        return [hit.item for hit in self.hits]

    def skipped(self) -> tuple[LegReport, ...]:
        return tuple(leg for leg in self.legs if leg.status != "ran")

    def crowded(self) -> tuple[LegReport, ...]:
        """The legs that ran but may have missed matches (`LegReport.crowded`)."""
        return tuple(leg for leg in self.legs if leg.crowded)


# --- Context -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContextLine:
    """One rendered line of a context section and the stored items behind it.
    `whole` is False when the line holds an excerpt of its item."""

    text: str
    sources: tuple[str, ...]
    kind: str = "message"
    whole: bool = True


@dataclass(frozen=True, slots=True)
class ContextSection:
    """A named section of a Context (DESIGN.md 8.2), its lines in reading order."""

    name: str
    lines: tuple[ContextLine, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(line.text for line in self.lines)

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(source for line in self.lines for source in line.sources))


@dataclass(frozen=True, slots=True)
class Context:
    """What `Memory.context()` assembled: the sections that have lines, in
    rendering order; `text`, those sections joined by blank lines; `tokens`,
    the text's estimated tokens; and a report for every search leg it ran."""

    text: str
    sections: tuple[ContextSection, ...]
    legs: tuple[LegReport, ...]
    tokens: int
    token_budget: int | None = None

    @property
    def sources(self) -> tuple[str, ...]:
        """The ids of every item in the context, in reading order."""
        return tuple(dict.fromkeys(source for section in self.sections for source in section.sources))

    def section(self, name: str) -> ContextSection | None:
        return next((section for section in self.sections if section.name == name), None)


# --- Flush ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StageReport:
    """What one write stage did in one `flush()` call (ADR 0076).

    `windows` counts the windows written; `model_calls` every chat call made,
    cache hits included; `written` and `dropped` count items by kind and by the
    reason validation refused them; `failed` and `skipped` hold one line per
    window that failed, or was given up on, in this call."""

    stage: str
    windows: int = 0
    model_calls: int = 0
    written: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)
    failed: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FlushResult:
    """What `flush()` did: one report per enabled stage in run order, the number
    of passes that found work, and the number of messages with no `index`, which
    no stage can reach. `flush()` raises `ProcessingError` when it is not `complete`.
    `deferred` is true when a flush ceiling (`flush.max_model_calls`, `flush.max_input_tokens`
    or `flush.deadline_seconds`) stopped it between work units; the next `flush()` continues."""

    stages: tuple[StageReport, ...] = ()
    passes: int = 0
    unindexed: int = 0
    deferred: bool = False

    @property
    def failed(self) -> bool:
        return any(report.failed for report in self.stages)

    @property
    def complete(self) -> bool:
        return not self.failed and self.unindexed == 0

    def stage(self, name: str) -> StageReport | None:
        return next((report for report in self.stages if report.stage == name), None)


@dataclass(frozen=True, slots=True)
class Retained:
    """One item's retention state, as `memory.retention.archived` lists it (ADR 0114)."""

    id: str
    kind: str
    state: str
    reason: str | None
    policy: str | None
    since: datetime | None
    decided_at: datetime | None
    touched_at: datetime | None
    retrievals: int
    retrieved_at: datetime | None
    conversation_id: str | None
