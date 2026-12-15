"""Helpers the keyword-search tests share (test_fulltext_*, test_crowding_not_shown,
test_query_conformance)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
CROWD = "Lisbon hotel Lisbon hotel Lisbon hotel"  # outranks a message that says "Lisbon" and "hotel" once
OTHERS = 500


def filter_after_search(cypher: str) -> str:
    """Keep the historical query's filter outside the index page.

    Relate 1.5 can push WHERE immediately following SEARCH into the index,
    backfilling a short page with hits from beyond $fetch. The comparison
    needs the same unfiltered first $fetch hits as the paged query.
    """
    return cypher.replace("SCORE AS score WHERE", "SCORE AS score WITH * WHERE", 1)


def bound(cypher: str, params: dict) -> dict:
    """Only the parameters the statement names."""
    return {name: value for name, value in params.items() if f"${name}" in cypher}


async def crowd_messages(store, n: int = OTHERS, *, user: str | None = None, text: str = CROWD) -> None:
    """`n` messages that outrank alice's, each of another user (or of `user`, in conversations of its own)."""
    rows = [{"id": f"crowd-{i}", "props": {"userId": user or f"other-{i}", "conversationId": f"c-other-{i}",
                                           "role": "user", "content": text, "index": 0,
                                           "createdAt": T0 + timedelta(seconds=i)}} for i in range(n)]
    await store.write("UNWIND $rows AS row MERGE (m:Message {id: row.id}) SET m += row.props", {"rows": rows})


class LimitedStore:
    """A store passing every call to `inner` that declares `fulltext_limits` as `limits` on every
    index (the store contract's member, ADR 0253), and keeps the `$text` of each read it is sent,
    by statement (`texts`)."""

    def __init__(self, inner, limits: tuple[int, int]) -> None:
        self.inner, self.limits = inner, limits
        self.texts: list[tuple[str, str]] = []

    def fulltext_limits(self, properties: int) -> tuple[int, int]:
        return self.limits

    async def read(self, cypher, params):
        if "text" in params:
            self.texts.append((cypher, params["text"]))
        return await self.inner.read(cypher, params)

    async def write(self, cypher, params):
        await self.inner.write(cypher, params)

    async def write_batch(self, ops):
        await self.inner.write_batch(ops)

    async def close(self):
        await self.inner.close()

    def sent(self, cypher: str) -> list[str]:
        """Each query `cypher` was sent with."""
        return [text for statement, text in self.texts if statement == cypher]
