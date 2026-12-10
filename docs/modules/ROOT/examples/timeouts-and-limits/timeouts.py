"""Give the library's own timeouts to a memory's chat and embedding calls."""

import asyncio
from dataclasses import replace

from neo4j_agent_memory import FlushConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder


async def main() -> None:
    # tag::timeouts[]
    config = MemoryConfig(embedding=replace(EMBEDDING, timeout_seconds=60.0),
                          flush=FlushConfig(call_timeout_seconds=120.0))
    memory = Memory(await RelateStore.open("./memory-timeouts.rl"), embedder=embedder, config=config)
    # end::timeouts[]
    await memory.setup()
    await memory.remember(Scope("alice", conversation_id="trip-planning"), [
        {"role": "user", "content": "Our budget for Lisbon is $6,200."},
    ])
    await memory.close()


asyncio.run(main())
