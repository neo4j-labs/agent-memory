"""Open the trip-planning memory read-only: reads work, writes are refused.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::read-only[]
    memory = Memory(await RelateStore.open("./memory.rl"), read_only=True)
    try:
        await memory.setup()  # checks the schema; writes nothing
        sessions = await memory.short_term.list_sessions(Scope("alice"))
        print("reads work:", sorted(s.id for s in sessions))
        try:
            await memory.remember(Scope("alice", conversation_id="trip-planning"), [{"role": "user", "content": "Hi"}])
        except ReadOnlyError as error:
            print("remember refused:", error)
        try:
            await memory.flush()
        except ReadOnlyError as error:
            print("flush refused:", error)
    finally:
        await memory.close()
    # end::read-only[]


asyncio.run(main())
