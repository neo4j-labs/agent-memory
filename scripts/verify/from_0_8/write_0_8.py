"""Write a small graph with the released package, no model key. Run by ../from_0_8.sh in that version's own environment.

    python write_0_8.py URI PASSWORD [--schema-only]
"""

import asyncio
import hashlib
import logging
import sys
from importlib.metadata import version

from neo4j_agent_memory import MemoryClient, MemorySettings
from neo4j_agent_memory.extraction.base import NoOpExtractor

logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)  # deprecations in 0.8's own queries


class HashEmbedder:
    """Stands in for a model: the same text gives the same vector."""

    dimensions = 16

    async def embed(self, text: str) -> list[float]:
        return [byte / 255 for byte in hashlib.sha256(text.encode()).digest()[: self.dimensions]]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


async def main(uri: str, password: str, schema_only: bool) -> None:
    settings = MemorySettings(neo4j={"uri": uri, "username": "neo4j", "password": password})
    async with MemoryClient(settings, embedder=HashEmbedder(), extractor=NoOpExtractor()) as client:
        print("neo4j-agent-memory", version("neo4j-agent-memory"), "connected")
        if schema_only:
            return
        say = client.short_term.add_message
        await say("trip-planning", "user", "Our budget for Lisbon is $6,200.", user_identifier="alice",
                  metadata={"channel": "web", "turn": 1})
        await say("trip-planning", "assistant", "Lisbon for two, $6,200. Flights first?", user_identifier="alice")
        await say("day-trip", "user", "Can you book Pena Palace in São Pedro de Sintra on 12 May?", user_identifier="bob")
        await say("day-trip", "assistant", "Sold out on 12 May. Shall I book 13 May?", user_identifier="bob")
        await say("no-user", "user", "Nobody passed a user here.")
        await client.short_term.add_messages_batch(
            "batch", [{"role": "user", "content": f"Batch message {n}", "metadata": {"n": n}} for n in range(5)],
            user_identifier="alice")
        await client.long_term.add_entity("Lisbon", "LOCATION", description="Capital of Portugal", geocode=False, enrich=False)
        await client.long_term.add_entity("Casa do Rio", "ORGANIZATION", geocode=False, enrich=False)
        await client.long_term.add_preference("seating", "Prefers window seats", context="flights", user_identifier="alice")
        await client.long_term.add_fact("Alice", "WORKS_AT", "Acme Corp", confidence=0.9)
        trace = await client.reasoning.start_trace("trip-planning", "Find a hotel", user_identifier="alice")
        step = await client.reasoning.add_step(trace.id, thought="Search near the river", action="hotel_search")
        await client.reasoning.record_tool_call(step.id, "hotel_search", {"city": "Lisbon", "max": 200},
                                                result=["Casa do Rio"], duration_ms=120)
        await client.reasoning.add_step(trace.id, thought="Good price", observation="$180 a night")
        await client.reasoning.complete_trace(trace.id, outcome="Booked Casa do Rio", success=True)
    print("wrote conversations, entities, a preference, a fact and a trace")


asyncio.run(main(sys.argv[1], sys.argv[2], "--schema-only" in sys.argv))
