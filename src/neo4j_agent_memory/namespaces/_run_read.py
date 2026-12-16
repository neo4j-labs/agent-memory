"""Grant-filtered run rows and their keyset cursor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any, Iterable, Iterator

from neo4j_agent_memory._scope_filter import run_query
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.namespaces._args import _aware
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.scope import Scope, _SessionScope, _literal_id
from neo4j_agent_memory.spaces import check, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def batches(items: Iterable[Any]) -> Iterator[list[Any]]:
    """Bound workbench lookups and updates to 1,000 items per statement."""
    iterator = iter(items)
    while batch := list(islice(iterator, 1000)):
        yield batch


def started_at(row: dict) -> datetime:
    return row.get("startedAt") or row["createdAt"]


@dataclass(frozen=True)
class RunCursor:
    time: datetime
    id: str

    @classmethod
    def decode(cls, after: str) -> RunCursor:
        try:
            timestamp, identifier = after.split("|", 1)
            start = datetime.fromisoformat(timestamp)
            _aware(start, "after")
            return cls(start, required_id(identifier, "after"))
        except (AttributeError, TypeError, ValueError):
            raise ValueError("invalid after cursor") from None

    def encode(self) -> str:
        return f"{self.time.isoformat()}|{self.id}"


@dataclass(frozen=True)
class RunPage:
    limit: int
    after: RunCursor | None = None


@dataclass(frozen=True)
class RunSelection:
    rows: list[dict]
    next_cursor: RunCursor | None = None


def user_reads(scope: Scope, *, numbers: bool) -> dict[str, str | None]:
    result = {s.space[5:]: s.part for s in readable(scope)
              if s.space.startswith("user:") and (numbers or s.part != "numbers")}
    if not result:
        raise VisibilityError("read permission required on user run content")
    return result


async def select_runs(memory: Memory, scope: Scope, selection: str | RunPage | None = None, *,
                      agent_id: str | None = None, aggregate: bool = False,
                      text_only: bool = False, fields: str = "summary",
                      since: datetime | None = None, end: datetime | None = None) -> RunSelection:
    """Select by id, a page, or all matching runs using the same grant policy."""
    _literal_id(agent_id)
    listing = not isinstance(selection, str)
    users = user_reads(scope, numbers=listing and not text_only)
    wildcard = "*" in users
    if agent_id is not None and not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")
    exact_users = []
    if isinstance(scope, _SessionScope):
        if listing and wildcard and agent_id is None:
            agents = {s.space[6:] for s in readable(scope) if s.space.startswith("agent:")}
            if "*" not in agents:
                agent_id = scope.agent_id
                if agent_id is None and len(agents) == 1:
                    agent_id = next(iter(agents))
                # A separate, exact user grant reaches that user's runs with
                # every agent. An explicit agent filter still narrows them.
                if not aggregate:
                    exact_users = [user for user in users if user != "*"]
        if agent_id is not None:
            check(scope, "read", "agent:" + agent_id)
        elif listing and wildcard:
            check(scope, "read", "agent:*")
    elif scope._wide == "agent":
        if agent_id is not None and scope.agent_id != agent_id:
            raise VisibilityError("read permission required on agent space")
        agent_id = scope.agent_id
    elif scope._wide != "workspace" and agent_id is not None and not aggregate:
        raise ValueError("agent_id filter requires a workspace scope")
    values: dict[str, Any] = {"excluded": sorted(await memory._forget.excluded_users())}
    if not wildcard:
        values.update({"userId": next(iter(users))} if len(users) == 1 else {"users": list(users)})
    if agent_id is not None:
        values["agentId"] = agent_id
    if exact_users:
        values["exactUsers"] = exact_users
    if since is not None:
        _aware(since, "since")
        if since.utcoffset() is None:
            raise ValueError("since must be a timezone-aware datetime")
        start = values["since"] = since.astimezone(UTC)
        if agent_id:
            # Raw zoned comparisons break instant ties by offset. Widen the
            # index range slightly, then check the exact UTC instant in Cypher.
            values["prev"] = start - timedelta.resolution if start > datetime.min.replace(tzinfo=UTC) else start
        if end is not None:
            values["end"] = end.astimezone(UTC)
    after = None
    match selection:
        case str(conversation_id):
            mode = "get"
            values["conversationId"] = conversation_id
        case RunPage(limit, after):
            mode = "list"
            values["limit"] = limit + 1
            if after is not None:
                values.update(afterTime=after.time, afterId=after.id)
        case None:
            mode = "aggregate"
    query = run_query(mode=mode, exact=len(users) == 1, wildcard=wildcard,
                      agent=agent_id, mixed=bool(exact_users), after=after is not None,
                      fields=fields, since=since is not None, daily=end is not None)
    # Like properties(c), omit absent values so trace fallbacks still apply.
    rows = [{k: v for k, v in row.items() if v is not None} for row in await memory._read(query, values)]
    if isinstance(selection, RunPage) and len(rows) > selection.limit:
        rows = rows[:selection.limit]
        return RunSelection(rows, RunCursor(started_at(rows[-1]), rows[-1]["id"]))
    return RunSelection(rows)
