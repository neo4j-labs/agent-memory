"""Schema management: the version record, setup() and migrate().

DESIGN.md sections 6.4 and 6.6. The store records its schema version and
embedding configuration in one `PipelineMeta` node. `setup()` creates the
current version on an empty store and otherwise only verifies; it never alters
a store at another version or one that NAMS provisioned. `migrate()` is the
explicit call that moves a store forward through ordered, idempotent steps.

Version 2 is final. A development draft must be rebuilt (ADR 0355).

The changelog of schema versions is `CHANGELOG.md` next to this module.
"""

from __future__ import annotations

import asyncio
import time
import weakref
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import EmbeddingMismatchError, ReadOnlyError, SchemaError, UpgradeRequiredError
from neo4j_agent_memory.schema import v1
from neo4j_agent_memory.schema import v2 as current
from neo4j_agent_memory.schema.shared import SchemaKind
from neo4j_agent_memory.stores.base import GUARD_ABORT_KEYS, GUARD_ABORT_LABEL, GraphStore, is_read_only

if TYPE_CHECKING:  # config imports schema.v1, so a runtime import here would be circular
    from neo4j_agent_memory.config import MemoryConfig

# `current` is the module of the schema version this library creates (`v2`): its declarations,
# its record fields and its refusal of another draft.
CURRENT_VERSION = current.SCHEMA_VERSION

# A store with no version record that NAMS provisioned (or whose upgrade from
# NAMS was interrupted). Never recorded; detected from the store's indexes.
PRE_VERSION = 0

# The schema record describes the whole store, so it is not tied to a
# workspace. NAMS's (id, workspaceId) constraint still applies to it.
META_WORKSPACE = ""

# Every vector index the core knows, with the filterable properties it needs.
EXPECTED_VECTOR_FILTERS: dict[str, tuple[str, ...]] = {
    obj.name: obj.filters for obj in current.SCHEMA_OBJECTS if obj.kind == SchemaKind.VECTOR
}
_NAMS_INDEX_NAMES = frozenset(o.name for o in v1.NAMS_NODE_OBJECTS)


class _Registry:
    """Store objects known, in this process, to hold a schema record: setup() or migrate()
    completed on them, or require_schema_record() found one. Weak, so a store that is
    dropped is forgotten. A store that cannot be weakly referenced or hashed is never held, and
    its record is read again at each check."""

    def __init__(self) -> None:
        self._stores: weakref.WeakSet[Any] = weakref.WeakSet()

    @staticmethod
    def _holdable(store: GraphStore) -> bool:
        try:
            weakref.ref(store)
            hash(store)
        except TypeError:
            return False
        return True

    def add(self, store: GraphStore) -> None:
        if self._holdable(store):
            self._stores.add(store)

    def discard(self, store: GraphStore) -> None:
        if self._holdable(store):
            self._stores.discard(store)

    def __contains__(self, store: GraphStore) -> bool:
        return self._holdable(store) and store in self._stores


_SET_UP = _Registry()
_BATCH_GUARDS = _Registry()
_LEVEL_KEYS: weakref.WeakKeyDictionary[GraphStore, bool] = weakref.WeakKeyDictionary()


async def ensure_batch_guard(store: GraphStore, names: frozenset[str] | None = None) -> None:
    """Install the additive rollback constraint for stores using the batch protocol."""
    if store in _BATCH_GUARDS:
        return
    if names is None:
        names = frozenset(row["name"] for row in await store.read(Q.SHOW_CONSTRAINTS, {}))
    for name, field in GUARD_ABORT_KEYS:
        if name not in names:
            await store.write(
                f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (g:{GUARD_ABORT_LABEL}) REQUIRE g.{field} IS UNIQUE", {},
            )
    _BATCH_GUARDS.add(store)


def remember_key_format(store: GraphStore, level_keys: bool) -> None:
    if _Registry._holdable(store):
        _LEVEL_KEYS[store] = level_keys


async def uses_level_keys(store: GraphStore) -> bool:
    """Upgraded stores keep their prefixed entity keys even with agents disabled."""
    if _Registry._holdable(store) and store in _LEVEL_KEYS:
        return _LEVEL_KEYS[store]
    rows = await store.read(
        "MATCH (m:PipelineMeta {id:'store',workspaceId:''}) RETURN m.levelEntityKeys AS prefixed", {})
    enabled = bool(rows and rows[0].get("prefixed"))
    remember_key_format(store, enabled)
    return enabled


async def reset_pending(store: GraphStore) -> bool:
    """Only an explicit reset permits fresh setup alongside surviving data."""
    return bool(await store.read(
        "MATCH (m:PipelineMeta {id:'schema:reset', workspaceId:''}) WHERE m.schemaVersion = $version "
        "RETURN 1 AS found", {"version": CURRENT_VERSION}))


async def reset(store: GraphStore) -> None:
    """Invalidate write admission before the first drop. An interrupted reset can be repeated."""
    _SET_UP.discard(store)
    _BATCH_GUARDS.discard(store)
    await store.write(
        "MATCH (m:PipelineMeta {id:'schema', workspaceId:''}) SET m.id = 'schema:reset' "
        "REMOVE m.embeddingDimensions, m.embeddingModel", {})
    for obj in await current.library_objects(store):
        await store.write(obj.drop_statement(), {})


_ERASURE_INDEXES = frozenset(o.name for o in current.ERASURE_INDEXES)
_REVIEW_INDEXES = frozenset(o.name for o in current.REVIEW_INDEXES)


def _require_migrated_indexes(names: frozenset[str]) -> None:
    if _ERASURE_INDEXES - names:
        raise UpgradeRequiredError("The version 2 store lacks the erasure indexes",
                                   "migrate() to backfill proposal support and create the erasure indexes")
    if _REVIEW_INDEXES - names:
        raise UpgradeRequiredError("The version 2 store lacks the review indexes",
                                   "migrate() to backfill SAME_AS.itemId and create the review indexes")


async def require_schema_record(store: GraphStore) -> None:
    """Refuse a write to a store with no schema record, or one recorded at another schema
    version or draft than this library's: such a write would leave data that setup() then refuses,
    or that the store's schema was not made for. A store the hosted service provisioned and that
    has not been migrated gets no exemption (ADR 0252). Raises SchemaError for no record, and the
    UpgradeRequiredError setup() would raise for another version or draft, before anything is
    written. Check the record and indexes on first use, then cache the result once setup() or migrate() has
    completed on it or a check has found its record current."""
    if store in _SET_UP:
        return
    record = await _read_record(store)
    version = _recorded_version(record)
    if version is None:
        raise SchemaError(
            "the store has no schema record: call setup() before writing to it "
            "(for a store that NAMS provisioned, migrate() first). Nothing was written"
        )
    refusal = _version_refusal(version, record.draft, CURRENT_VERSION)
    if refusal is not None:
        raise UpgradeRequiredError(f"{refusal.found}; nothing was written", refusal.required)
    indexes = await store.read(Q.SHOW_INDEXES, {})
    if indexes:
        _require_migrated_indexes(frozenset(row["name"] for row in indexes))
    _SET_UP.add(store)


@dataclass(frozen=True)
class _SchemaRecord:
    """The store's schema record. `version` is None in a record an interrupted upgrade from NAMS
    left, which holds only the embedding dimensions. A draft marks an obsolete store."""

    version: int | None
    draft: object
    embedding_model: str | None
    embedding_dimensions: int | None


async def _read_record(store: GraphStore) -> _SchemaRecord | None:
    """The schema record, or None when the store has none."""
    rows = await store.read(Q.META_READ, {"id": v1.META_ID, "workspaceId": META_WORKSPACE})
    if not rows:
        return None
    row = rows[0]
    return _SchemaRecord(version=row["schemaVersion"], draft=row["schemaDraft"], embedding_model=row["embeddingModel"],
                         embedding_dimensions=row["embeddingDimensions"])


@dataclass(frozen=True)
class TransferSchema:
    version: int
    embedding_model: str | None
    embedding_dimensions: int

    def properties(self) -> dict:
        return dict(schemaVersion=self.version, embeddingModel=self.embedding_model,
                    embeddingDimensions=self.embedding_dimensions)


async def transfer_schema(store: GraphStore) -> TransferSchema:
    """Read current transfer metadata from the store, including on a reopened workspace."""
    record = await _read_record(store)
    version = _recorded_version(record)
    if version is None:
        raise SchemaError("the store has no schema record: call setup() before exporting")
    refusal = _version_refusal(version, record.draft, CURRENT_VERSION)
    if refusal:
        raise UpgradeRequiredError(refusal.found, refusal.required)
    if type(record.embedding_dimensions) is not int or record.embedding_dimensions <= 0:
        raise SchemaError("the store has no valid embedding dimensions")
    return TransferSchema(version, record.embedding_model, record.embedding_dimensions)


def _recorded_version(record: _SchemaRecord | None) -> int | None:
    """The version a record holds; None for no record, or for the record an interrupted upgrade from
    NAMS left (no version). Raises SchemaError for a version that is not a positive integer."""
    if record is None or record.version is None:
        return None
    if not isinstance(record.version, int) or record.version < 1:
        raise SchemaError(f"the schema record holds an invalid version {record.version!r}")
    return record.version


def _version_refusal(version: int, draft: object, target: int) -> UpgradeRequiredError | None:
    """The refusal of a store recorded at another version than `target`, or at another draft of it."""
    if version < target:
        return UpgradeRequiredError(f"The store is at schema version {version}",
                                    f"migrate() to bring it to schema version {target}")
    if version > target:
        return UpgradeRequiredError(
            f"The store is at schema version {version}, newer than this library's {target}",
            f"a release of neo4j-agent-memory that supports schema version {version}",
        )
    return current.draft_refusal(version, draft)


@dataclass(frozen=True)
class Migration:
    """One step from `source` to `target`. `apply(store, dimensions)` must be
    idempotent: an interrupted run is finished by running it again."""

    source: int
    target: int
    description: str
    apply: Callable[[GraphStore, int], Awaitable[None]]


@dataclass(frozen=True)
class SchemaStatus:
    version: int
    embedding_model: str | None
    embedding_dimensions: int
    action: str  # "created", "verified", "migrated" or "current"
    applied: tuple[str, ...] = ()


async def _upgrade_from_nams(store: GraphStore, dimensions: int) -> None:
    # Record the dimension before dropping NAMS's vector indexes, which are the
    # only other record of it. A record with no schemaVersion still reads as a
    # NAMS store, but a resumed run with another dimension is refused instead
    # of re-creating the indexes at a size the stored embeddings do not have.
    meta = {"embeddingDimensions": dimensions}
    await store.write(Q.META_WRITE, {"id": v1.META_ID, "workspaceId": META_WORKSPACE, "meta": meta})
    await current.normalize_hosted_users(store)
    for statement in v1.upgrade_from_nams_statements(dimensions):
        await store.write(statement, {})


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        PRE_VERSION,
        1,
        "Upgrade a NAMS-provisioned store to schema version 1: store shared items (userId '') with no "
        "userId, copy Conversation.userId onto its "
        "messages, drop and re-create NAMS's seven vector indexes with filterable properties, and add "
        "the core's constraints and indexes.",
        _upgrade_from_nams,
    ),
    Migration(1, current.SCHEMA_VERSION, current.STEP_DESCRIPTION, current.upgrade_from_v1),
)


class _IndexState(StrEnum):
    """The state SHOW INDEXES reports for an index. Neo4j builds an index in the background
    (POPULATING); Relate's are ONLINE as soon as they exist."""

    ONLINE = "ONLINE"
    POPULATING = "POPULATING"
    FAILED = "FAILED"

    @classmethod
    def of(cls, reported: str) -> _IndexState:
        """The state a SHOW INDEXES row reports; any state other than ONLINE or FAILED means the
        index is still being built."""
        return cls(reported) if reported in (cls.ONLINE, cls.FAILED) else cls.POPULATING


_SETTLED = frozenset({_IndexState.ONLINE, _IndexState.FAILED})


@dataclass(frozen=True)
class _SchemaGaps:
    """The indexes and constraints of the current schema version a store lacks, those that failed
    to build, and those Neo4j is still building, by name."""

    missing_indexes: tuple[str, ...]
    missing_constraints: tuple[str, ...]
    failed_indexes: tuple[str, ...]
    building_indexes: tuple[str, ...]


@dataclass(frozen=True)
class _StoreState:
    record: _SchemaRecord | None  # None when the store has no schema record
    vector_indexes: dict[str, tuple[tuple[str, ...], int | None]]  # name -> (filterable properties, dimensions)
    has_data: bool
    reset: bool
    index_states: dict[str, _IndexState]  # every index, by name
    constraint_names: frozenset[str]

    @property
    def index_names(self) -> frozenset[str]:
        return frozenset(self.index_states)

    def schema_gaps(self) -> _SchemaGaps:
        """What the current schema version declares and the store lacks or is still building."""
        present = current.DECLARED_INDEXES & self.index_names
        return _SchemaGaps(
            # The skill job index was added to schema 2 later. Existing jobs
            # stay readable without it and setup() must not alter existing stores.
            missing_indexes=tuple(sorted(current.DECLARED_INDEXES - self.index_names - {current.SKILL_JOB_INDEX.name})),
            missing_constraints=tuple(sorted(current.DECLARED_CONSTRAINTS - self.constraint_names)),
            failed_indexes=tuple(sorted(n for n in present if self.index_states[n] == _IndexState.FAILED)),
            building_indexes=tuple(sorted(n for n in present if self.index_states[n] not in _SETTLED)),
        )

    def stale_vector_indexes(self) -> list[str]:
        """Known vector indexes that lack the filterable properties the current version declares."""
        return sorted(
            name
            for name, (filters, _) in self.vector_indexes.items()
            if name in EXPECTED_VECTOR_FILTERS and set(filters) != set(EXPECTED_VECTOR_FILTERS[name])
        )


async def setup(
    store: GraphStore,
    config: MemoryConfig,
    *,
    migrations: Sequence[Migration] = MIGRATIONS,
    index_timeout: float = 300.0,
    read_only: bool = False,
) -> SchemaStatus:
    """Create the current schema on an empty store, or verify a store already at it.

    Verification checks node keys. A writable store also gains constraints for
    newly allowed relationship types and an unrecorded model is pinned to the
    configured one. Raises UpgradeRequiredError for a store at another version or one NAMS
    provisioned, and EmbeddingMismatchError when the configured embedding does
    not match the store's. Neither case changes the store.

    With `read_only`, or on a store opened read-only, nothing is written: an empty
    store raises ReadOnlyError and the model is not pinned.
    """
    read_only = read_only or is_read_only(store)
    target = _target(migrations)
    state = await _inspect(store)
    version = _classify(state)
    record = state.record
    if version is None and read_only:
        raise ReadOnlyError("the store has no schema, and creating it is a write")
    if version is None:
        _check_embedding(state, config)
        for statement in current.fresh_store_statements(config.embedding.dimensions):
            await store.write(statement, {})
        await current.ensure_relationship_keys(store, config.long_term.allowed_relations)
        await _await_indexes(store, index_timeout)
        await current.create_origin(store)
        if state.reset:
            # Reuse the original store identity and its entity key format.
            await store.write(
                "MATCH (m:PipelineMeta {id:'schema:reset', workspaceId:''}) SET m.id = 'schema', "
                "m.embeddingModel = $model, m.embeddingDimensions = $dimensions",
                {"model": config.embedding.model, "dimensions": config.embedding.dimensions})
        else:
            remember_key_format(store, False)
            await _write_record(store, CURRENT_VERSION, config.embedding.model, config.embedding.dimensions)
        applied = await _run(store, config, CURRENT_VERSION, target, migrations, config.embedding.model, index_timeout)
        _BATCH_GUARDS.add(store)
        _SET_UP.add(store)
        return SchemaStatus(target, config.embedding.model, config.embedding.dimensions, "created", applied)
    if version == PRE_VERSION:
        # A partially completed NAMS upgrade has already installed some of version
        # one's filters. Those indexes still need space, but they are no longer bare.
        stale = [name for name in state.stale_vector_indexes() if not state.vector_indexes[name][0]]
        found = (
            f"The store was provisioned by NAMS: vector indexes {', '.join(stale)} have no filterable properties"
            if stale
            else "The store holds NAMS data but no schema record (an upgrade from NAMS was started and not finished)"
        )
        raise UpgradeRequiredError(found, f"migrate() to bring it to schema version {target}")
    refusal = _version_refusal(version, record.draft, target)
    if refusal is not None:
        raise refusal
    _check_embedding(state, config)
    dimensions = record.embedding_dimensions if record.embedding_dimensions is not None else config.embedding.dimensions
    if version == CURRENT_VERSION:
        _require_migrated_indexes(state.index_names)
        await _check_declared(store, state, index_timeout)
        await current.check_literal_ids(store)
        if not read_only:
            await ensure_batch_guard(store, state.constraint_names)
        await current.check_node_keys(store)
        missing = [key for key in current.additional_relationship_keys(config.long_term.allowed_relations)
                   if key.name not in state.constraint_names]
        if read_only and missing:
            raise SchemaError("missing relationship constraints: " + ", ".join(key.name for key in missing))
        if missing:
            await current.ensure_relationship_keys(store, [key.label for key in missing])
            await _await_indexes(store, index_timeout)
    _SET_UP.add(store)
    if read_only:
        return SchemaStatus(version, record.embedding_model, dimensions, "verified")
    model = await _pin_model(store, record, config, version, dimensions)
    return SchemaStatus(version, model, dimensions, "verified")


async def migrate(
    store: GraphStore,
    config: MemoryConfig,
    *,
    migrations: Sequence[Migration] = MIGRATIONS,
    index_timeout: float = 300.0,
    convert_judgements: bool = False,
) -> SchemaStatus:
    """Move the store forward to the current schema version, one step at a time.

    The version record is written after each step, so an interrupted run
    resumes where it stopped. On a store already current this changes nothing.
    """
    if type(convert_judgements) is not bool:
        raise TypeError("convert_judgements must be a bool")
    target = _target(migrations)
    state = await _inspect(store)
    version = _classify(state)
    if version is None:
        return await setup(store, config, migrations=migrations, index_timeout=index_timeout)
    draft = state.record.draft if state.record is not None else None  # a NAMS store has no record
    # An older version is what migrate() moves forward; a newer one, or another draft, is refused.
    refusal = current.draft_refusal(version, draft) if version < target else _version_refusal(version, draft, target)
    if refusal is not None:
        raise refusal
    if version < target and is_read_only(store):
        raise ReadOnlyError(f"migrate() writes, and the store is open read-only; it stays at schema version {version}")
    _check_embedding(state, config)
    recorded_model = state.record.embedding_model if state.record is not None else None
    model = config.embedding.model if config.embedding.model is not None else recorded_model
    applied = await _run(store, config, version, target, migrations, model, index_timeout, convert_judgements)
    if not applied:
        if not is_read_only(store):
            await ensure_batch_guard(store, state.constraint_names)
        if version == CURRENT_VERSION:
            missing = (_ERASURE_INDEXES | _REVIEW_INDEXES) - state.index_names
            if missing and is_read_only(store):
                raise ReadOnlyError("migrate() needs a writable store to upgrade the version 2 indexes")
            if missing & _REVIEW_INDEXES:
                await current.review_keys(store, write=False)
                await current.review_keys(store, write=True)
                applied += ("Backfill SAME_AS.itemId and add the version 2 review indexes.",)
            if missing & _ERASURE_INDEXES:
                await current.backfill_support(store)
                applied += ("Backfill proposal support and add the version 2 erasure indexes.",)
            # Install indexes last. A crash during either backfill leaves migration required.
            for index in (*current.ERASURE_INDEXES, *current.REVIEW_INDEXES):
                if index.name in missing:
                    await store.write(index.statement(), {})
            if missing or any(state.index_states[name] != _IndexState.ONLINE for name in _REVIEW_INDEXES):
                await _await_indexes(store, index_timeout)
        model = await _pin_model(store, state.record, config, version, config.embedding.dimensions)
    else:
        _BATCH_GUARDS.add(store)
    _SET_UP.add(store)
    return SchemaStatus(target, model, config.embedding.dimensions, "migrated" if applied else "current", applied)


def _target(migrations: Sequence[Migration]) -> int:
    for migration in migrations:
        if migration.target <= migration.source:
            raise SchemaError(f"migration {migration.description!r} does not move forward")
    sources = [migration.source for migration in migrations]
    if len(sources) != len(set(sources)):
        raise SchemaError("two migrations start from the same schema version")
    return max([CURRENT_VERSION, *(migration.target for migration in migrations)])


async def _run(
    store: GraphStore,
    config: MemoryConfig,
    version: int,
    target: int,
    migrations: Sequence[Migration],
    model: str | None,
    index_timeout: float,
    convert_judgements: bool = False,
) -> tuple[str, ...]:
    by_source = {migration.source: migration for migration in migrations}
    applied: list[str] = []
    while version < target:
        migration = by_source.get(version)
        if migration is None:
            raise SchemaError(f"no migration from schema version {version} towards {target}")
        if migration.apply is current.upgrade_from_v1:
            await current.upgrade_from_v1(store, config.embedding.dimensions,
                                          relations=config.long_term.allowed_relations,
                                          convert_judgements=convert_judgements)
            remember_key_format(store, True)
        else:
            await migration.apply(store, config.embedding.dimensions)
        await _await_indexes(store, index_timeout)
        await _write_record(store, migration.target, model, config.embedding.dimensions)
        applied.append(migration.description)
        version = migration.target
    return tuple(applied)


async def _inspect(store: GraphStore) -> _StoreState:
    record = await _read_record(store)
    vectors = {
        row["name"]: (tuple(row["properties"][1:]), _dimensions(row["options"]))
        for row in await store.read(Q.SHOW_VECTOR_INDEXES, {})
    }
    indexes = await store.read(Q.SHOW_INDEXES, {})
    constraints = frozenset(row["name"] for row in await store.read(Q.SHOW_CONSTRAINTS, {}))
    has_data = bool(await store.read(Q.ANY_DATA, {}))
    return _StoreState(
        record=record,
        vector_indexes=vectors,
        has_data=has_data,
        reset=record is None and await reset_pending(store),
        index_states={row["name"]: _IndexState.of(row["state"]) for row in indexes},
        constraint_names=constraints,
    )


def _classify(state: _StoreState) -> int | None:
    """The store's schema version, PRE_VERSION for a NAMS store, None when empty."""
    version = _recorded_version(state.record)
    if version is not None:
        return version
    if state.stale_vector_indexes():
        return PRE_VERSION
    if state.has_data and not state.reset:
        if state.index_names & _NAMS_INDEX_NAMES:
            return PRE_VERSION
        raise SchemaError(
            "The store holds data but no schema record and no NAMS schema; it was not created by "
            "neo4j-agent-memory 1.x or NAMS, so neither setup() nor migrate() will change it"
        )
    return None


async def _check_declared(store: GraphStore, state: _StoreState, timeout: float) -> None:
    """Raise SchemaError, changing nothing, when an index or constraint the current schema version
    declares is missing or failed; wait for one Neo4j is still building."""
    gaps = state.schema_gaps()
    guard_names = {name for name, _ in GUARD_ABORT_KEYS}
    missing_constraints = tuple(name for name in gaps.missing_constraints if name not in guard_names)
    named = (("missing indexes", gaps.missing_indexes), ("missing constraints", missing_constraints),
             ("indexes that failed to build", gaps.failed_indexes))
    phrases = [f"{what}: {', '.join(names)}" for what, names in named if names]
    if phrases:
        raise SchemaError(
            f"The store is at schema version {CURRENT_VERSION}, but not every index and constraint that version "
            f"declares is usable ({'; '.join(phrases)}). "
            "setup() does not re-create them: create each one as the graph schema reference describes "
            "(or drop a failed index first), then call setup() again"
        )
    if gaps.building_indexes:
        await _await_indexes(store, timeout)


def _check_embedding(state: _StoreState, config: MemoryConfig) -> None:
    """Raise EmbeddingMismatchError when the configured embedding differs from the vector indexes'
    size or from what the store's record holds (a store with no record holds nothing to compare)."""
    dimensions = config.embedding.dimensions
    wrong = sorted(
        f"{name} ({dims})"
        for name, (_, dims) in state.vector_indexes.items()
        if name in EXPECTED_VECTOR_FILTERS and dims is not None and dims != dimensions
    )
    if wrong:
        raise EmbeddingMismatchError(
            f"embedding.dimensions is {dimensions}, but these vector indexes are sized differently: {', '.join(wrong)}"
        )
    record = state.record
    if record is None:
        return
    if record.embedding_dimensions is not None and record.embedding_dimensions != dimensions:
        raise EmbeddingMismatchError(
            f"embedding.dimensions is {dimensions}, but the store was set up for {record.embedding_dimensions}"
        )
    model = config.embedding.model
    if model is not None and record.embedding_model is not None and model != record.embedding_model:
        raise EmbeddingMismatchError(
            f"embedding.model is {model!r}, but the store's embeddings were made with {record.embedding_model!r}"
        )


async def _pin_model(
    store: GraphStore, record: _SchemaRecord | None, config: MemoryConfig, version: int, dimensions: int
) -> str | None:
    """The store's embedding model, recording the configured one if it has none.

    Without this a store set up with no model would accept any model later.
    Call only after _check_embedding.
    """
    recorded = record.embedding_model if record is not None else None
    model = config.embedding.model
    if model is None or recorded is not None:
        return recorded
    await _write_record(store, version, model, dimensions)
    return model


def _dimensions(options: Any) -> int | None:
    value = ((options or {}).get("indexConfig") or {}).get("vector.dimensions")
    return int(value) if value is not None else None


async def _write_record(store: GraphStore, version: int, model: str | None, dimensions: int) -> None:
    meta = {"schemaVersion": version, "embeddingModel": model,
            "embeddingDimensions": dimensions}
    await store.write(Q.META_WRITE, {"id": v1.META_ID, "workspaceId": META_WORKSPACE, "meta": meta})


async def _await_indexes(store: GraphStore, timeout: float) -> None:
    """Wait until every index is online. Neo4j populates indexes in the
    background; Relate's are online as soon as they are created."""
    deadline = time.monotonic() + timeout
    delay = 0.05
    while True:
        pending = [row for row in await store.read(Q.SHOW_INDEXES, {}) if _IndexState.of(row["state"]) != _IndexState.ONLINE]
        failed = [row["name"] for row in pending if _IndexState.of(row["state"]) == _IndexState.FAILED]
        if failed:
            raise SchemaError(f"indexes failed to build: {', '.join(failed)}")
        if not pending:
            return
        if time.monotonic() > deadline:
            names = ", ".join(f"{row['name']} ({row['state']})" for row in pending)
            raise SchemaError(f"indexes not online after {timeout:.0f}s: {names}")
        await asyncio.sleep(delay)
        delay = min(delay * 2, 1.0)
