"""Share the one writable Relate connection with the sync application."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from relate import OperationalError

from neo4j_agent_memory import Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore
from notice import review_notice


async def main() -> None:
    config = MemoryConfig().with_values({"agents.enabled": True, "curation.enabled": True})
    with TemporaryDirectory() as folder:
        path = Path(folder) / "workspace.rl"
        async with Memory(await RelateStore.open(path), config=config) as memory:
            await memory.setup()
            try:
                other = await RelateStore.open(path)
            except OperationalError as error:
                print("Second writer", str(error).partition(":")[0])
            else:
                await other.close()
                raise RuntimeError("Unexpected second writer")
            await review_notice(memory, memory)


asyncio.run(main())
