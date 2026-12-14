"""The story of `01-one-agent-relate.ipynb`: an Acme Cloud support agent helps Dana (user id `dana`),
platform lead at Northwind Labs, over three conversations in three weeks. Northwind Labs' database
plan changes between the first and the second. The agent diagnoses connection problems four times with
up to three tools, and those runs become a skill.

- `USER`, `START` and `day()`: the user id and the story's clock (2026-11-02 09:00 UTC is day 0).
- `CONVERSATIONS`: the three support tickets, each a `Ticket` whose messages are two minutes apart.
- `ENTITIES`, `RELATIONS`, `SLOTS`: what the stand-in model is taught (the notebook's models cell
  uses them only when no model key is set).
- `RUNS`: the agent's four diagnosis runs, each a `Run` of `RunStep`s.
- `QUESTION`: the new question the retrieval cells ask.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

USER = "dana"
START = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)


def day(n: int, hour: int = 9, minute: int = 0) -> datetime:
    """The story's clock: `n` days after `START`, at `hour:minute` UTC."""
    return START + timedelta(days=n, hours=hour - 9, minutes=minute)


@dataclass(frozen=True)
class Ticket:
    """One support conversation: its id, when it starts, and its messages, each a dict with
    `role`, `content` and `created_at`, ready for `Memory.remember()`."""

    id: str
    start: datetime
    messages: tuple[dict[str, Any], ...]


def _ticket(conversation_id: str, start: datetime, turns: list[tuple[str, str]]) -> Ticket:
    return Ticket(conversation_id, start, tuple(
        {"role": role, "content": content, "created_at": start + timedelta(minutes=2 * i)}
        for i, (role, content) in enumerate(turns)))


CONVERSATIONS: tuple[Ticket, ...] = (
    _ticket("ticket-101", day(0), [
        ("user", "Hi, I'm Dana, I lead the platform team at Northwind Labs. We are based in Berlin."),
        ("user", "Northwind Labs' ingestion service runs on Acme Postgres in the eu-central region. "
                 "Northwind Labs is on the Standard plan."),
        ("user", "Since this morning the ingestion service gets 'too many connections' errors."),
        ("assistant", "The Standard plan allows 100 connections. Are you using a connection pooler?"),
        ("user", "No pooler yet. I prefer answers with CLI examples rather than console screenshots."),
        ("assistant", "Then put PgBouncer in front of Acme Postgres: `acme pg pooler enable --mode transaction`."),
        ("user", "That fixed it, the errors stopped. Thanks!"),
    ]),
    _ticket("ticket-117", day(9), [
        ("user", "Hello again. Last week Northwind Labs moved from the Standard plan to the Premium plan."),
        ("user", "From now on please always include the region in your answers, we run in several."),
        ("user", "The ingestion service now uses PgBouncer, but we see connection timeouts at night."),
        ("assistant", "Premium allows 500 connections. The timeouts match your nightly batch; raise the pool size."),
        ("user", "We decided to raise the PgBouncer pool size to 200 instead of adding a read replica."),
        ("user", "It works now, the timeouts are resolved."),
    ]),
    _ticket("ticket-130", day(20), [
        ("user", "Dana from Northwind Labs here. Can you check our backup schedule on Acme Postgres?"),
        ("assistant", "Backups run daily at 02:00 UTC in eu-central and are kept for 14 days on Premium."),
        ("user", "I'd rather keep them for 30 days; I prefer longer retention for audits."),
    ]),
)

# What the stand-in is taught. A real model reads the messages itself and is given none of this.
# Names: (type, description).
ENTITIES: dict[str, tuple[str, str | None]] = {
    "Dana": ("person", "Platform lead at Northwind Labs"),
    "Northwind Labs": ("organization", "Dana's company, a customer of Acme Cloud"),
    "Acme Cloud": ("organization", "The cloud provider"),
    "Acme Postgres": ("object", "Acme Cloud's managed PostgreSQL service"),
    "PgBouncer": ("object", "A connection pooler for PostgreSQL"),
    "ingestion service": ("object", "Northwind Labs' data ingestion service"),
    "Berlin": ("location", None),
    "eu-central": ("location", "An Acme Cloud region"),
}
# Relations: (source, pattern, target, type), found when one user message names both ends and
# matches the pattern.
RELATIONS: list[tuple[str, str, str, str]] = [
    ("Dana", r"\bteam at\b", "Northwind Labs", "WORKS_AT"),
    ("Northwind Labs", r"\bbased in\b", "Berlin", "LOCATED_IN"),
    ("Northwind Labs", r"\bruns on\b", "Acme Postgres", "USES"),
    ("ingestion service", r"\bruns on\b", "Acme Postgres", "USES"),
    ("Acme Postgres", r"\bin the eu-central\b", "eu-central", "LOCATED_IN"),
    ("ingestion service", r"\buses\b", "PgBouncer", "USES"),
]
# Slots: (pattern, subject, predicate), a value that holds one value at a time. The last match in a
# message is the value, so "moved from the Standard plan to the Premium plan" gives Premium.
SLOTS: list[tuple[str, str, str]] = [(r"\b(?:on|to|from) the (\w+) plan\b", "Northwind Labs", "database plan")]


@dataclass(frozen=True)
class RunStep:
    """One step of a run: why, what, and the one tool it called with its result and status."""

    thought: str
    action: str
    tool: str
    arguments: dict[str, Any]
    result: Any
    status: str


@dataclass(frozen=True)
class Run:
    """One run of a task by the support agent, filed under the conversation it served, at the time
    `at` it ran."""

    conversation_id: str
    task: str
    steps: tuple[RunStep, ...]
    outcome: str
    success: bool
    at: datetime


def _plan(customer: str, result: Any, status: str = "success") -> RunStep:
    return RunStep("Check the plan's connection limit", "look up the plan", "get_plan",
                   {"customer": customer}, result, status)


def _metrics(customer: str, result: Any) -> RunStep:
    return RunStep("Compare with the live connections", "read the metrics", "get_db_metrics",
                   {"customer": customer}, result, "success")


RUNS: tuple[Run, ...] = (
    Run("ticket-101", "Diagnose connection errors on Acme Postgres for Northwind Labs", (
        _plan("northwind", {"plan": "Standard", "max_connections": 100}),
        _metrics("northwind", {"connections": 100, "pooler": False}),
        RunStep("Find the fix", "search the knowledge base", "search_kb", {"q": "too many connections"},
                ["KB-221 Enable PgBouncer"], "success"),
    ), "Enabled PgBouncer; the errors stopped", True, day(0, 9, 15)),
    Run("ticket-117", "Diagnose connection timeouts on Acme Postgres for Northwind Labs", (
        _plan("northwind", {"plan": "Premium", "max_connections": 500}),
        _metrics("northwind", {"connections": 180, "pooler": True, "peak": "02:00"}),
        RunStep("Find guidance on pool size", "search the knowledge base", "search_kb",
                {"q": "pgbouncer pool size timeouts"}, ["KB-305 Sizing PgBouncer pools"], "success"),
    ), "Raised the pool size to 200; the timeouts are resolved", True, day(9, 9, 15)),
    Run("ticket-118", "Diagnose connection errors on Acme Postgres for Contoso", (
        _plan("contoso", {"plan": "Standard", "max_connections": 100}),
        _metrics("contoso", {"connections": 97}),
        RunStep("Find the fix", "search the knowledge base", "search_kb", {"q": "too many connections"},
                ["KB-221 Enable PgBouncer"], "success"),
    ), "Enabled PgBouncer for Contoso", True, day(9, 14)),
    Run("ticket-119", "Diagnose connection errors on Acme Postgres for Fabrikam", (
        _plan("fabrikam", None, "error"),
    ), "Could not read the plan; escalated", False, day(10, 11)),
)

QUESTION = "Northwind Labs has connection errors again on Acme Postgres. What should I check?"
