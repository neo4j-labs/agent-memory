"""Exercise bounded extraction and a recorded embedding failure offline."""

import asyncio
from functools import partial

from neo4j_agent_memory.memory.async_utils import gather_bounded

MESSAGES = ["Visit Paris", "Visit Rome", "Visit Oslo"]


def progress(done: int, total: int) -> None:
    print(f"Extraction progress: {done}/{total}")


async def extract(message: str) -> str:
    await asyncio.sleep(0)
    return message.split()[-1]


async def main() -> None:
    jobs = [partial(extract, message) for message in MESSAGES]
    entities = await gather_bounded(jobs, max_concurrency=2, on_progress=progress)
    assert entities == ["Paris", "Rome", "Oslo"]
    print("Write order:", ", ".join(entities))
    pending = set(entities)
    failed = 0
    embedded = 0
    for entity in entities:
        if entity == "Rome":
            failed += 1
            continue
        pending.remove(entity)
        embedded += 1
        print(f"Embedding progress: {embedded}/{len(entities)}")
    print(f"Backfill: embedded={embedded} failed={failed} remaining={len(pending)}")
    assert pending == {"Rome"}
    print("Retry:", ", ".join(sorted(pending)))


if __name__ == "__main__":
    asyncio.run(main())
