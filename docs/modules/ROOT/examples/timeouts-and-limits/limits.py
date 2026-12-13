"""Bound one flush() by time, cache model calls, and read what they used."""

import asyncio

from neo4j_agent_memory import DistillConfig, FlushConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory.model_calls import FileCache, ModelCaller
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm


async def main() -> None:
    # tag::calls[]
    calls = ModelCaller(cache=FileCache("./model-calls"))
    config = MemoryConfig(embedding=EMBEDDING, distill=DistillConfig(enabled=True),
                          flush=FlushConfig(deadline_seconds=600.0))
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=config, calls=calls)
    # end::calls[]
    await memory.setup()
    await memory.remember(Scope("alice", conversation_id="trip-planning"), [
        {"role": "user", "content": "Our budget for Lisbon is $6,200."},
        {"role": "user", "content": "I always take a window seat."},
    ])

    # tag::deadline[]
    try:
        result = await memory.flush()
        while result.deferred:
            if result.held:
                await asyncio.sleep(1)
            result = await memory.flush()
    except ProcessingError as error:
        print("some windows failed; the next flush() tries them again:", error)
    # end::deadline[]

    # tag::ledger[]
    for row in calls.ledger.rows():
        print(f"{row.stage:8} {row.model:22} requests={row.requests} cache_hits={row.cache_hits} "
              f"failed={row.failed_requests} tokens_in={row.input_tokens} tokens_out={row.output_tokens}")
    # end::ledger[]

    await memory.close()


asyncio.run(main())
