"""A store file has one writer at a time: a second open of a file that is open is refused."""

import asyncio

from neo4j_agent_memory import Memory, Scope, StoreError
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::second[]
        try:
            other = await RelateStore.open("./memory.rl")  # the same file, while it is open
            await other.close()
        except Exception as error:
            reason = str(error).partition(":")[0]  # the message goes on with the file's full path
            print("second open refused:", f"{type(error).__module__}.{type(error).__name__}", "-", reason)
        # end::second[]
    finally:
        await memory.close()

    # tag::closed[]
    try:
        await memory.search("Lisbon", Scope("alice"))
    except StoreError as error:
        print("after close:", type(error).__name__, "-", error)
    # end::closed[]


asyncio.run(main())
