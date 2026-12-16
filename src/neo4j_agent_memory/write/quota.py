"""Charge agent statements and entity contributions atomically with the data they create."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from datetime import timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import QuotaError

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

Op = tuple[str, Mapping[str, Any]]


@asynccontextmanager
async def charged(memory: Memory, ops: Sequence[Op]) -> AsyncIterator[Sequence[Op]]:
    amounts: Counter[str] = Counter()
    for query, params in ops:
        if query == Q.CONTRIBUTIONS_WRITE:
            amounts.update(row["agentId"] for row in params["contributions"] if row.get("source") != "admin")
        elif query in (Q.FACTS_WRITE, Q.FACT_CREATE, Q.DECISIONS_WRITE):
            amounts.update(row["props"]["agentId"] for row in params["statements"] if "agentId" in row["props"])
        elif query in (Q.DECISION_RECORD, Q.PlacedDecision.RECORD) and "agentId" in params["props"]:
            amounts[params["props"]["agentId"]] += 1
        elif query in (Q.DECISION_OUTCOME_SET, Q.PlacedDecision.OUTCOME) and "quotaAgent" in params:
            amounts[params["quotaAgent"]] += 1
    if not amounts:
        yield ops
        return
    limit = memory.config.agents.max_items_per_day
    if limit is None:
        raise QuotaError("charging a quota requires agents.max_items_per_day")
    day = memory._now().astimezone(timezone.utc).date().isoformat()
    async with memory._serial("agent-quota"):
        charges: list[Op] = []

        async def check() -> None:
            for _, params in charges:
                rows = await memory._read(Q.QUOTA_COUNT, {"id": params["id"]})
                if (rows[0]["used"] if rows else 0) + params["amount"] > limit:
                    raise QuotaError("agents.max_items_per_day exceeded for this UTC day")

        for agent, amount in sorted(amounts.items()):
            charges.append((Q.QUOTA_CHARGE, {"id": f"quota:{day}:{agent}", "amount": amount, "limit": limit}))
        await check()
        try:
            yield [*charges, *ops]
        except Exception:
            # Another process can win between the check and the atomic increment.
            # The constraint in QUOTA_CHARGE rolls back the whole losing batch.
            await check()
            raise
