"""A read-only open of a file that does not exist is an error, and creates nothing."""

import asyncio
import os

from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    path = "./memroy.rl"  # a typo for ./memory.rl
    try:
        await RelateStore.open(path, read_only=True)
    except Exception as error:  # relate-db's own error
        print(f"open refused for {path}: {type(error).__name__}")
    print("file created:", os.path.exists(path))


asyncio.run(main())
