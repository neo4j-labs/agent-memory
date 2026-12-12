"""The write path's failure policy (ADR 0235, which refines ADR 0136): which failed windows count
towards giving up on them, and the evidence it rests on.

A failure counts towards `flush.max_failures` only with evidence that the stage's model works, so
that the fault is the window's own: an unreadable reply (an `OutputError`, a reply the LLM flagged
`unusable_reply` included) always counts; any other failed call counts when the model answered some
other call of the stage in the same flush, or, since the window last failed, in any flush, as the
store's evidence record says; an embedding failure needs the same evidence from the stage's embedder.
A rate limit, an outage or a timeout never counts (`failure_kind`). A failure that does not count is
reported with a note at the end of its line: `NOT_COUNTED` when nothing showed that the model works
(a fixed text a caller can match), `NEVER_COUNTED` for a transient failure despite it.

The evidence records: per stage, `evidence:<stage>` for its model and `evidence:<stage>:embedder` for
its embedder, holding when it last answered a fresh call (not a cache hit, not a window needing no
call) and under which model; written at most once per record per flush, at the end of its passes,
dated by the cursor write of the latest window written after its own fresh answer; read only when a
window that failed before fails again with no evidence in its flush (`Evidence.assess`).

What this module needs of a stage run is small: the stage's name and model, the embedding model, and
the store's read and write entries, which `Evidence` is built with and `assess` and `write_evidence`
are given. The runner, the outcome stage and the community summaries all apply it.
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterator, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_embedding
from neo4j_agent_memory.embedding import _embed_query
from neo4j_agent_memory.write.llm import EmbeddingCallError, OutputError

ERROR_CHARS = 500  # of a failure line in a stage's report, and of the error kept on a cursor
_NOTE_CHARS = 80  # room kept at the end of a failure line for its note

# --- How a failed call is classified -------------------------------------------------------------


class FailureKind(enum.StrEnum):
    """What a failed call's exception says of its cause (`failure_kind`). Each value is a plain
    string, so it compares equal to the text a caller or a stored record holds."""

    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    OUTAGE = "outage"
    BAD_REQUEST = "bad_request"
    UNKNOWN = "unknown"


# The transient kinds, which never count, and how a failure line says why.
TRANSIENT_NOTES = {FailureKind.RATE_LIMIT: "a rate limit", FailureKind.TIMEOUT: "a timeout",
                   FailureKind.OUTAGE: "the provider is unavailable"}
TRANSIENT = frozenset(TRANSIENT_NOTES)

# Class names, anywhere in an exception's MRO, of the timeouts and connection errors that the clients
# behind neo4j-graphrag's LLM classes raise: Python's TimeoutError and ConnectionError (and their
# subclasses), openai's and anthropic's APITimeoutError and APIConnectionError, httpx's
# TimeoutException family and ConnectError, requests' Timeout, ConnectTimeout and ReadTimeout,
# urllib3's and botocore's ReadTimeoutError, ConnectTimeoutError, NewConnectionError,
# EndpointConnectionError and ConnectionClosedError, aiohttp's ServerTimeoutError and client
# connection errors (its ConnectionTimeoutError and SocketTimeoutError among the timeouts), and
# google.api_core's DeadlineExceeded. A timeout name is read before a connection one (botocore's
# ConnectTimeoutError is both). Python's asyncio.TimeoutError is TimeoutError itself, and aiohttp's
# ClientConnectorCertificateError is a ClientConnectorError, so both are covered through the MRO.
# Considered and left out: urllib3's TimeoutStateError (a timeout set wrongly, a configuration error,
# not a timeout), aiohttp's HTTPRequestTimeout (a server's response class, never raised by a client
# call), and names seen only in packages no LLM or embedder client here uses (AsyncTimeoutError,
# the Neo4j driver's errors, which never reach this classification). A name missed is "unknown",
# which counts only with evidence that the model works.
#
# What was read in installed code (neo4j-graphrag 1.24): how each LLM class wraps a provider's error
# (`raise LLMGenerationError(e)` inside the except block for OpenAI, Azure OpenAI, Anthropic, Mistral,
# Ollama and Cohere's invoke; `from e` for Bedrock, Gemini, Vertex AI and Cohere's structured call),
# and what its rate-limit handler raises (tenacity's RetryError caused by its RateLimitError). NOT
# verified, because no provider SDK is installed where this was built, so taken from memory of those
# SDKs and tested only with fakes: an integer `status_code` on openai's and anthropic's
# APIStatusError, mistralai's SDKError, cohere's ApiError and ollama's ResponseError (-1 when it has
# none); the class names here; botocore's ClientError carrying its status in `response` and google's
# errors in `code`, so neither has a `status_code`.
_TIMEOUT_NAMES = frozenset({
    "TimeoutError", "APITimeoutError", "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
    "PoolTimeout", "Timeout", "ReadTimeoutError", "ConnectTimeoutError", "ServerTimeoutError", "ConnectionTimeoutError",
    "SocketTimeoutError", "DeadlineExceeded",
})
_CONNECTION_NAMES = frozenset({
    "ConnectionError", "APIConnectionError", "ConnectError", "NewConnectionError", "EndpointConnectionError",
    "ConnectionClosedError", "ClientConnectionError", "ClientConnectorError",
})
_CHAIN_LIMIT = 32


def _chain(error: BaseException) -> Iterator[BaseException]:
    """The exception and the ones it was raised from or while handling, outermost first, as
    Python's traceback shows them: the cause, else the context unless it was suppressed."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(seen) < _CHAIN_LIMIT:
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None


def _status_kind(status: Any) -> FailureKind | None:
    if isinstance(status, bool) or not isinstance(status, int) or not 400 <= status <= 599:
        return None  # not an HTTP error status (ollama gives -1 when it has none)
    if status == 429:
        return FailureKind.RATE_LIMIT
    if status == 408:
        return FailureKind.TIMEOUT
    if status == 409 or status >= 500:
        return FailureKind.OUTAGE
    return FailureKind.BAD_REQUEST


def failure_kind(error: BaseException) -> FailureKind:
    """What a failed call's exception says of its cause, a `FailureKind`. An integer HTTP `status_code` anywhere in the chain decides,
    the outermost one first (408 a timeout, 429 a rate limit, 409 and 5xx an outage, any other
    4xx a bad request; the attribute ADR 0235 lets the core read). Only with no status in the
    chain is it read by type, outermost first: neo4j-graphrag's RateLimitError, then a timeout or
    a connection error by its class name. The RateLimitError is read only then because
    neo4j-graphrag raises it for any error whose text holds "429" or "rate limit" (a 400 that
    counts "142942 tokens" included), with the real error below it. A provider whose errors carry
    their status otherwise (Bedrock's, Vertex AI's and Gemini's) is "unknown" unless the error is
    a timeout or a connection error."""
    links = list(_chain(error))
    for link in links:
        kind = _status_kind(getattr(link, "status_code", None))
        if kind is not None:
            return kind
    for link in links:
        names = {cls.__name__ for cls in type(link).__mro__}
        if "RateLimitError" in names:
            return FailureKind.RATE_LIMIT
        if names & _TIMEOUT_NAMES:
            return FailureKind.TIMEOUT
        if names & _CONNECTION_NAMES:
            return FailureKind.OUTAGE
    return FailureKind.UNKNOWN


# --- The verdict on one failure ------------------------------------------------------------------

NOT_COUNTED = "not counted towards flush.max_failures"  # no evidence that the model works
NEVER_COUNTED = "never counted towards flush.max_failures"  # transient, though other calls answered


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether a failure counts towards `flush.max_failures`: it does when `note` is None;
    otherwise `note` is what its failure line ends with."""

    note: str | None = None

    @property
    def counted(self) -> bool:
        return self.note is None

    def line(self, line: str, limit: int = ERROR_CHARS) -> str:
        """The failure line, cut to `limit`, with the note at its end when the failure does not count."""
        line = line[:limit]
        return line if self.note is None else f"{line[:limit - _NOTE_CHARS]} ({self.note})"


COUNTED = Verdict()


def give_up(verdict: Verdict, failures: int, max_failures: int) -> tuple[int, bool]:
    """The failures counted so far after this one, and whether the item is given up on: the one
    rule the runner's windows and units, the outcome stage's items and the community summaries
    apply. A failure that does not count leaves the count as it was."""
    if not verdict.counted:
        return failures, False
    return failures + 1, failures + 1 >= max_failures


# --- The evidence ---------------------------------------------------------------------------------

EVIDENCE_ID_PREFIX = "evidence:"


def evidence_id(stage: str) -> str:
    """The id of the record of a stage's model answering."""
    return f"{EVIDENCE_ID_PREFIX}{stage}"


def embedder_evidence_id(stage: str) -> str:
    """The id of the record of a stage's embedder answering."""
    return f"{EVIDENCE_ID_PREFIX}{stage}:embedder"


@dataclass(slots=True)
class Fresh:
    """The fresh answers one window's (or unit's) own calls got: not served by the cache."""

    chat: int = 0
    embeddings: int = 0

    @property
    def any(self) -> bool:
        return bool(self.chat or self.embeddings)


@dataclass(slots=True)
class EvidenceSource:
    """What shows that one thing a stage calls, its model or its embedder, works: `count` fresh
    answers in this flush, `at` the cursor-write time of the latest window written after one of
    its own, and the store's record of it (`record`, under `model`)."""

    record: str
    model: str | None
    missing: str  # why a failure does not count when there is no evidence
    count: int = 0
    at: Any = None


@contextlib.contextmanager
def scoped(var: contextvars.ContextVar[Any], value: Any) -> Iterator[Any]:
    """Set a context variable for the duration of a block, and put it back after."""
    token = var.set(value)
    try:
        yield value
    finally:
        var.reset(token)


# The window (or unit) whose task is running: its own fresh answers (`Evidence.window`).
_WINDOW: contextvars.ContextVar[Fresh | None] = contextvars.ContextVar("window_fresh", default=None)


class Evidence:
    """One stage run's evidence that its model and its embedder work, owned by the stage run."""

    def __init__(self, stage: str, model: str | None, embedding_model: str | None) -> None:
        self.chat = EvidenceSource(evidence_id(stage), model, "the model answered no call")
        self.embedder = EvidenceSource(embedder_evidence_id(stage), embedding_model, "no other embedding succeeded")

    def source_for(self, error: BaseException) -> EvidenceSource:
        return self.embedder if isinstance(error, EmbeddingCallError) else self.chat

    def window(self) -> contextlib.AbstractContextManager[Fresh]:
        """The scope of one window's (or unit's) work: the fresh answers its own calls get are
        counted in what it yields, which the write site passes to `written`."""
        return scoped(_WINDOW, Fresh())

    def answered(self) -> None:
        """The model itself (not the cache) answered a call of the stage, readably: evidence for this
        flush, and its window's own."""
        self.answered_unreadable()
        window = _WINDOW.get()
        if window is not None:
            window.chat += 1

    def answered_unreadable(self) -> None:
        """The model itself answered a call of the stage, but its reply cannot be read: evidence for
        this flush only, since the try fails."""
        self.chat.count += 1

    def absorb(self, other: Evidence) -> None:
        """Add a sub-run's evidence to this run's: its counts, and its record times when later."""
        for mine, theirs in ((self.chat, other.chat), (self.embedder, other.embedder)):
            mine.count += theirs.count
            if theirs.at is not None and (mine.at is None or theirs.at > mine.at):
                mine.at = theirs.at

    def embedded(self, n: int) -> None:
        """The embedder returned `n` embeddings for the stage, none of them from the cache."""
        self.embedder.count += n
        window = _WINDOW.get()
        if window is not None:
            window.embeddings += n

    def written(self, fresh: Fresh, at: Any) -> None:
        """A window or unit was written with its cursor at `at` after its own calls got `fresh`
        answers: the time each record with a fresh answer takes."""
        if fresh.chat:
            self.chat.at = at
        if fresh.embeddings:
            self.embedder.at = at

    async def assess(self, error: BaseException,
                     stored: Callable[[EvidenceSource], Awaitable[bool]] | None = None) -> Verdict:
        """The verdict on a failed window, unit or item. `stored`, given only when the window has a
        previous failure, asks the store whether its record shows a fresh answer since then; it is
        asked only when this flush has no evidence and the failure is neither unreadable nor
        transient."""
        if isinstance(error, OutputError):
            return COUNTED
        source = self.source_for(error)
        kind = failure_kind(error)
        evidence = source.count > 0
        if not evidence and stored is not None and kind not in TRANSIENT:
            evidence = await stored(source)
        if not evidence:
            return Verdict(f"{NOT_COUNTED}: {source.missing}")
        if kind in TRANSIENT:
            return Verdict(f"{NEVER_COUNTED}: {TRANSIENT_NOTES[kind]}")
        return COUNTED

    def ops(self) -> list[tuple[str, Mapping[str, Any]]]:
        """The EVIDENCE_WRITE statements due at the end of a flush: one per record with a fresh
        answer in it, none otherwise."""
        return [(Q.EVIDENCE_WRITE, {"id": source.record, "at": source.at, "model": source.model})
                for source in (self.chat, self.embedder) if source.at is not None]


async def has_stored_evidence(read: Callable[..., Awaitable[Sequence[Mapping[str, Any]]]], source: EvidenceSource,
                              cursor: str) -> bool:
    """Whether the store's record for `source` names the model it has now and is newer than the
    window's previous failure (its cursor `cursor`, last written with an error): one statement,
    sent only on the failure path."""
    rows = await read(Q.EVIDENCE_READ, {"id": source.record, "cursorId": cursor})
    return bool(rows) and rows[0]["found"] is True and rows[0]["model"] == source.model and rows[0]["newer"] is True


async def write_evidence(write: Callable[[Sequence[tuple[str, Mapping[str, Any]]]], Awaitable[Any]],
                         evidence: Sequence[Evidence]) -> None:
    """At the end of a flush's passes, or of `run_stage`, record what answered fresh in it: at most
    one statement per record, in one write, none when nothing did. No clock is read here: the
    times come from the cursor writes, so a flush's writes stay deterministic."""
    ops = [op for each in evidence for op in each.ops()]
    if ops:
        await write(ops)


# --- The embedder inside a stage ------------------------------------------------------------------


class GuardedEmbedder:
    """The embedder as a stage run hands it to `embed_texts`: what the embedder raises becomes
    `EmbeddingCallError` inside the call, so `memory.calls` ledgers it as a failed request and the
    runner fails the window; a vector of the wrong length raises `EmbeddingLengthError`, a
    configuration error that stops the flush; `returned` counts the embeddings it gave (cache hits
    never reach it)."""

    def __init__(self, embedder: Any, stage: str, model: str, dimensions: int,
                 timeout: float | None = None) -> None:
        self._embedder = embedder
        self._stage = stage
        self._model = model
        self._dimensions = dimensions
        self._timeout = timeout
        self.returned = 0

    async def async_embed_query(self, text: str) -> list[float]:
        try:
            vector = await _embed_query(self._embedder, text, timeout=self._timeout)
        except Exception as error:  # noqa: BLE001 - every embedder failure is a window failure
            raise EmbeddingCallError(self._stage, self._model, error) from error
        vector = check_embedding(vector, self._dimensions)
        self.returned += 1
        return vector

