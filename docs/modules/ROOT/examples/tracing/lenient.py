"""What happens when the trace cannot be recorded: logged by default, raised with strict=True.

Run agent.py first: it writes ./memory.rl. The memory is opened read-only, so recording fails.
"""

import asyncio
import logging
import sys

from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tracing import traced

logging.basicConfig(stream=sys.stdout, format="%(levelname)s %(name)s: %(message)s")


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"), read_only=True)
    try:
        await memory.setup()
        bob = Scope("bob", conversation_id="day-trip")

        # tag::lenient[]
        @traced(memory, scope=bob)
        async def answer(question: str) -> str:
            return "The palace opens at 9:30."

        print("result:", await answer("When does Pena Palace open?"))
        # end::lenient[]

        # tag::strict[]
        @traced(memory, scope=bob, strict=True)
        async def answer_strictly(question: str) -> str:
            print("this line is not reached")
            return "The palace opens at 9:30."

        try:
            await answer_strictly("When does Pena Palace open?")
        except ReadOnlyError as error:
            print("ReadOnlyError:", error)
        # end::strict[]
    finally:
        await memory.close()


asyncio.run(main())
