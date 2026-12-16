"""What the memory API returns, and the mapping to stored names.

Python names are snake_case. Stored property names are NAMS's camelCase, and a
few differ in meaning as well as case (a step's `thought` is NAMS's
`reasoning`). Rows come back from the query module under stored names; each
model's `from_row` is the one place that maps them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Generic, Mapping, Sequence, TypeVar

from neo4j_agent_memory.scope import Principal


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
    agent_id: str | None = None
    effective_verdict: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any], messages: tuple[Message, ...] = (),
                 judgement: Mapping[str, Any] | None = None) -> Conversation:
        """`judgement`: a current row of `queries.CONVERSATION_JUDGEMENTS`, or None."""
        judged = judgement or {}
        return _from_row(cls, row, messages=messages, agent_id=row.get("agentId"), judged_verdict=judged.get("verdict"),
                         effective_verdict=judged.get("effectiveVerdict"),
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
    identifier: str | None = None
    rev: str | None = None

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
    identifier: str | None = None
    rev: str | None = None
    merged_into: str | None = None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Fact:
        return _from_row(cls, row, merged_into=row.get("mergedInto"))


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
    identifier: str | None = None
    rev: str | None = None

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
    identifier: str | None = None
    rev: str | None = None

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
            rule_ids=tuple(rules), identifier=row.get("identifier"), rev=row.get("rev"),
        )


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    text: str
    category: str | None
    said_at: datetime
    user_id: str | None


@dataclass(frozen=True, slots=True)
class Observation:
    id: str
    content: str
    conversation_id: str | None
    start_time: datetime | None
    end_time: datetime | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Reflection:
    id: str
    content: str
    conversation_id: str | None
    kind: str | None
    superseded_by_id: str | None
    created_at: datetime
    updated_at: datetime | None


@dataclass(frozen=True, slots=True)
class Community:
    id: str
    name: str
    summary: str | None
    size: int
    user_id: str | None


@dataclass(frozen=True, slots=True)
class Skill:
    id: str
    name: str
    description: str | None
    status: str
    version: str | None
    skill_md: str | None


@dataclass(frozen=True, slots=True)
class Provenance:
    """The writer of one revision. A program can supply an id without a kind."""

    stage: str | None
    prompt: str | None
    model: str | None
    principal: Principal | None
    user_id: str | None
    agent_id: str | None
    principal_id: str | None = None


@dataclass(frozen=True, slots=True)
class LookupResult:
    """One readable revision of the requested memory, without derivation links."""

    identifier: str
    rev: str
    parent_revs: tuple[str, ...]
    rev_at: datetime | None
    origin: str
    space: str | None
    conflict: str | None
    provenance: Provenance
    item: Fact | Preference | Decision | Rule | Entity | Observation | Reflection | Community | Skill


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
    conflict_id: str | None = None

    @property
    def legs(self) -> tuple[str, ...]:
        return tuple(self.scores)


@dataclass(frozen=True, slots=True)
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
    conflict_id: str | None = None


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
    elapsed_seconds: float | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class FlushResult:
    """What `flush()` did: one report per enabled stage in run order, the number
    of passes that found work, and the number of messages with no `index`, which
    no stage can reach. `flush()` raises `ProcessingError` when it is not `complete`.
    `deferred` is true if a ceiling stopped the call or a peer held work. `held` lists
    (stage, conversation id) and (analysis step, user or space key) pairs skipped
    for the call. Wait between calls when it is nonempty."""

    stages: tuple[StageReport, ...] = ()
    passes: int = 0
    unindexed: int = 0
    deferred: bool = False
    held: tuple[tuple[str, str], ...] = ()
    elapsed_seconds: float | None = field(default=None, compare=False)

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

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class Page(Generic[_T]):
    items: tuple[_T, ...]
    next: str | None


@dataclass(frozen=True, slots=True)
class TranscriptItem:
    kind: str
    created_at: datetime
    message: Message | None = None
    step: Step | None = None


@dataclass(frozen=True, slots=True)
class RunSummary:
    id: str
    user_id: str
    agent_id: str
    started_at: datetime
    completed_at: datetime | None
    duration_ms: int | None
    token_count: int
    message_count: int
    step_count: int
    tool_call_count: int
    success: bool | None
    extraction_state: dict[str, str]
    kind: str | None = None
    subject: str | None = None
    task: str | None = None
    outcome: str | None = None
    first_user_message: str | None = None
    effective_verdict: str | None = None
    verdict_score: float | None = None
    verdict_count: int = 0


@dataclass(frozen=True, slots=True)
class Run(RunSummary):
    transcript: tuple[TranscriptItem, ...] = ()


@dataclass(frozen=True, slots=True)
class Agent:
    id: str
    name: str
    description: str | None
    workspace_id: str | None
    slug: str | None
    domain: str | None
    framework: str | None
    status: str
    deleted_at: datetime | None
    judge_on_complete: bool
    expected_tools: tuple[str, ...]
    criteria_revision: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class CriteriaRevision:
    id: str
    agent_id: str
    revision: int
    criteria: tuple[str, ...]
    created_at: datetime
    created_by: str | None
    created_by_kind: str | None


@dataclass(frozen=True, slots=True)
class ReviewItem:
    id: str
    kind: str
    source_id: str
    target_id: str
    source_name: str
    target_name: str
    entity_type: str
    similarity: float
    method: str | None
    evidence: str | None
    status: str
    reason: str | None
    decided_by: str | None
    decided_at: datetime | None
    created_at: datetime
    target_type: str
    decided_by_kind: str | None
    item_id: str | None = None
    item_kind: str | None = None
    text: str | None = None
    score: float | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    support: tuple[dict[str, Any], ...] = ()
    target_space: str | None = None
    stage: str | None = None
    rule: str | None = None
    wordings_differ: bool = False


@dataclass(frozen=True, slots=True)
class ReleaseResult:
    released: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class OntologyRevision:
    id: str
    ontology_id: str
    revision: int
    schema: str
    created_at: datetime
    created_by: str | None
    created_by_kind: str | None


@dataclass(frozen=True, slots=True)
class Ontology:
    id: str
    name: str
    source: str
    created_at: datetime
    workspace_default: bool
    latest_revision: OntologyRevision


@dataclass(frozen=True, slots=True)
class DistillJob:
    id: str
    stage: str
    skill_id: str | None
    error: str | None


@dataclass(frozen=True, slots=True)
class SkillInfo:
    id: str
    agent_id: str
    space: str
    status: str
    version: str
    step_count: int
    coverage: float
    drift_status: str
    drift_reason: str | None
    name: str | None
    description: str | None
    steps: tuple[str, ...]
    quality_warnings: tuple[str, ...]
    grounding: tuple[str, ...]
    published_at: datetime | None
    published_by: str | None
    published_by_kind: str | None


@dataclass(frozen=True, slots=True)
class CriterionResult:
    criterion: str
    met: bool
    note: str


@dataclass(frozen=True, slots=True)
class Verdict:
    id: str
    source: str
    value: str
    score: float | None
    rationale: str | None
    criteria: tuple[CriterionResult, ...]
    criteria_revision_id: str | None
    model: str | None
    prompt: str | None
    by: str | None
    by_kind: str | None
    created_at: datetime

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Verdict:
        criteria = tuple(CriterionResult(**item) for item in json.loads(row.get("criteria") or "[]"))
        return cls(row["id"], row["source"], row["value"], row.get("score"), row.get("rationale"), criteria,
                   row.get("criteriaRevisionId"), row.get("model"), row.get("prompt"), row.get("by"),
                   row.get("byKind"), row["createdAt"])


@dataclass(frozen=True, slots=True)
class Counts:
    """Workspace inventory. Multi-label nodes count once under each label."""

    nodes: int
    relationships: int
    indexes: int
    by_label: dict[str, int]


@dataclass(frozen=True, slots=True)
class AgentStats:
    runs: int
    in_progress: int
    completed: int
    succeeded: int
    failed: int
    success_rate: float | None
    average_steps: float
    average_tool_calls: float
    tool_failure_rate: float | None
    judged: int
    average_score: float | None
    extraction_counts: dict[str, int]
    open_run: bool
    last_started_at: datetime | None


@dataclass(frozen=True, slots=True)
class DayPoint:
    day: date
    runs: int
    succeeded: int
    failed: int
    average_steps: float
    tool_failure_rate: float | None
    tokens: int
    success_rate: float | None


@dataclass(frozen=True, slots=True)
class Marker:
    id: str
    agent_id: str
    kind: str
    label: str
    at: datetime


@dataclass(frozen=True, slots=True)
class ToolUsage:
    name: str
    calls: int
    failures: int
    failure_share: float
    average_duration_ms: float | None
    expected: bool


@dataclass(frozen=True, slots=True)
class ToolGap:
    name: str
    successes: int
    failures: int
    timeouts: int
    empty_answers: int
    diagnosis: str
    run_ids: tuple[str, ...]
    snippets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UnmetCriterion:
    criterion: str
    runs: int
    run_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RunObservation:
    id: str
    run_id: str | None
    content: str
    classification: str | None


@dataclass(frozen=True, slots=True)
class RunSet:
    id: str
    agent_id: str
    name: str
    description: str | None
    created_at: datetime
    filter: str | None
    held_out: bool
    conversation_ids: tuple[str, ...]
    held_elsewhere: int
    erased_members: int


@dataclass(frozen=True, slots=True)
class RunSetMetrics:
    runs: int
    completed: int
    succeeded: int
    failed: int
    success_rate: float | None
    average_steps: float
    average_tool_calls: float
    tool_failure_rate: float | None
    average_duration_ms: float | None
    average_tokens: float
    judged: int
    average_score: float | None
    verdicts: dict[str, int]
    held_elsewhere: int
    erased: int


@dataclass(frozen=True, slots=True)
class RunSetComparison:
    left: RunSetMetrics
    right: RunSetMetrics
    delta: RunSetMetrics
