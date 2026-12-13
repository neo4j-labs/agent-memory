"""Per-flush model-call ceilings and sent-call accounting."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Mapping

from neo4j_agent_memory.model_calls import Usage, estimate_tokens
from neo4j_agent_memory.write.leases import FlushLeases

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun


class _Sent:
    """Whether one call's request went out: `metered_call` calls it at the point it sends.
    With a `FlushBudget`, the send is what the call and (without a `ModelCaller`) its
    request's estimated tokens are counted at."""

    __slots__ = ("budget", "done")

    def __init__(self, budget: FlushBudget | None = None) -> None:
        self.budget = budget
        self.done = False

    def __call__(self, request: Mapping[str, Any] | None = None) -> None:
        self.done = True
        if self.budget is not None and request is not None:
            self.budget.sent(request)


class FlushBudget:
    """One flush()'s ceilings (`flush.max_model_calls`, `flush.max_input_tokens`,
    `flush.deadline_seconds`): what its chat calls have spent so far, and whether a ceiling
    has been reached. Only fresh chat calls count (a cache hit is not sent, an embedding
    call is not a chat call); with a `ModelCaller` the tokens are what its ledger records
    for them, without one the estimate of each request's text. A ceiling reached makes the
    current flush stop between its work units: no further round, unit, batch or after-pass
    step starts, the work in flight finishes and is written, and the rest waits for the
    next flush(), whose cursors resume where this one stopped."""

    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.leases = FlushLeases(memory)
        self.calls = 0
        self.tokens = 0
        self.count_tokens = memory.config.flush.max_input_tokens is not None
        self.started = time.monotonic()
        self.deferred = False

    def sent(self, request: Mapping[str, Any]) -> None:
        self.calls += 1
        if self.count_tokens and self.memory.calls is None:
            self.tokens += estimate_tokens(json.dumps(request, sort_keys=True))

    def usage(self, usage: Usage) -> None:
        """What a sent call answered with, as the ledger records it (a cache hit never runs)."""
        if self.count_tokens and self.memory.calls is not None:
            self.tokens += usage.input_tokens

    def reached(self) -> str | None:
        """The dotted key of the first ceiling reached, or None."""
        settings = self.memory.config.flush
        if settings.max_model_calls is not None and self.calls >= settings.max_model_calls:
            return "flush.max_model_calls"
        if settings.max_input_tokens is not None and self.tokens >= settings.max_input_tokens:
            return "flush.max_input_tokens"
        if settings.deadline_seconds is not None and time.monotonic() - self.started >= settings.deadline_seconds:
            return "flush.deadline_seconds"
        return None

    def checkpoint(self, run: StageRun) -> bool:
        """Whether the next work unit may start; otherwise defer it and the rest of the flush."""
        ceiling = self.reached()
        if ceiling is None:
            return True
        self.defer(run, ceiling)
        return False

    def defer(self, run: StageRun, ceiling: str) -> None:
        """Stop the flush after the work in flight: the report of the stage that stopped
        names the ceiling, and `FlushResult.deferred` says so."""
        if self.deferred:
            return
        self.deferred = True
        limit = getattr(self.memory.config.flush, ceiling.removeprefix("flush."))
        run.notes.append(f"{ceiling}={limit} reached; the remaining work is deferred to the next flush")
