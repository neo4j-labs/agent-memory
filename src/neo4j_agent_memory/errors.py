"""The core's exceptions.

Engine errors (from the neo4j driver or relate-db) are not wrapped: they reach
the caller unchanged, with the engine's own codes and retryability.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j_agent_memory.models import FlushResult


class AgentMemoryError(Exception):
    """Base class of every error the core raises itself."""


class RemoteError(AgentMemoryError):
    """An HTTP request failed, or the remote service returned an invalid response."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        self.message = message
        super().__init__(f"HTTP {status}: {message}" if status is not None else message)


class ConfigError(AgentMemoryError, ValueError):
    """A configuration value is invalid or unknown."""


class ConflictError(AgentMemoryError, ValueError):
    """Stored state prevents the requested operation."""


class StaleError(ConflictError):
    """The state used for the operation changed. Refresh before retrying."""


class HookError(AgentMemoryError, ValueError):
    """A configured hook failed or returned a value of the wrong type."""

    def __init__(self, message: str, *, hook: str) -> None:
        self.hook = hook
        super().__init__(message)


class EmbeddingLengthError(AgentMemoryError, ValueError):
    """An embedding does not have the configured number of dimensions.

    Neither engine refuses such a write; the node would silently drop out of
    vector search, so the core refuses it first.
    """


class StoreError(AgentMemoryError):
    """The store cannot be used: it is closed, it declares a `GraphStore` member
    wrongly, or it is a `RelateStore` marked broken (its connection was closed after
    a failed rollback, or could not be returned to autocommit), which raises this
    for every later call. `committed` is true when the failing batch was committed."""

    def __init__(self, message: str, *, committed: bool = False) -> None:
        self.committed = committed
        super().__init__(message)


class SchemaError(AgentMemoryError):
    """The store's schema is not one the core can use as it stands."""


class UpgradeRequiredError(SchemaError):
    """The store is at a different schema version or draft, or was provisioned by NAMS.

    `found` describes the store, `required` what has to happen before the core
    can use it. `setup()` raises this and never alters such a store; a write into
    a store recorded at another schema version or draft raises it too, before
    anything is written.
    """

    def __init__(self, found: str, required: str) -> None:
        self.found = found
        self.required = required
        super().__init__(f"{found}. Needed: {required}")


class EmbeddingMismatchError(SchemaError):
    """The configured embedding model or dimension differs from the store's."""


class ReadOnlyError(AgentMemoryError):
    """A write was attempted through a Memory opened with read_only=True, or on a
    store opened read-only."""


class NotFoundError(AgentMemoryError, LookupError):
    """A write refers to something that does not exist in the caller's scope:
    a trace, a step, a decision or an entity."""


class ScopeError(AgentMemoryError):
    """A write targets a node that belongs to another scope, such as a
    conversation id already used by another user."""


class QuotaError(AgentMemoryError):
    """This write would exceed the agent's daily item quota."""


class VisibilityError(AgentMemoryError):
    """The caller's scope or grants do not allow this operation."""

    def __init__(self, message: str, *, permission: str | None = None, space: str | None = None) -> None:
        self.permission = permission
        self.space = space
        super().__init__(message)


class IdConflictError(ScopeError):
    """A write gives an id that already names a record of its scope with other
    values. Ids are not reused: nothing is written."""


class AnalyticsUnavailableError(AgentMemoryError):
    """A job needs Graph Data Science and the store's database does not have it."""


class LocalStoreError(AgentMemoryError):
    """A local operation or a slice violated the cache's constraints."""


class SnapshotError(AgentMemoryError):
    """A snapshot cannot be taken or restored: the store is in use, the target is
    not empty or has another schema, or the file is not a snapshot of this store."""


class ProcessingError(AgentMemoryError):
    """`flush()` finished what it could, and the store is still not fully processed:
    a window failed, or some messages have no `index` and no stage can reach them.
    `result` is the `FlushResult` of the call (ADR 0076)."""

    @classmethod
    def _for_stage(cls, stage: str, message: str) -> ProcessingError:
        """Give a single-stage failure the same report shape as flush()."""
        from neo4j_agent_memory.models import FlushResult, StageReport

        return cls(FlushResult(stages=(StageReport(stage=stage, failed=(message,)),)))

    def __init__(self, result: FlushResult) -> None:
        self.result = result
        parts = []
        failed = [f"{report.stage}: {line}" for report in result.stages for line in report.failed]
        if failed:
            shown = "; ".join(failed[:5]) + ("; ..." if len(failed) > 5 else "")
            parts.append(f"{len(failed)} window(s) failed ({shown})")
        if result.unindexed:
            parts.append(
                f"{result.unindexed} message(s) have no `index`, so no stage can process them; "
                "backfill Message.index first"
            )
        super().__init__("processing is not complete: " + ". ".join(parts or ["unknown reason"]))
