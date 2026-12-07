"""A run that raises: the trace is completed as failed, and the exception goes on unchanged.

Run agent.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tracing import tool, traced


@tool
async def find_tickets(site: str, day: str) -> list[str]:
    raise ConnectionError("the ticket service is not answering")


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        bob = Scope("bob", conversation_id="day-trip")

        # tag::failing[]
        @traced(memory, scope=bob)
        async def plan_day_trip(request: str) -> str:
            days = await find_tickets("Monserrate Palace", "14 May")
            return f"Found {len(days)} days."

        try:
            await plan_day_trip("Book Monserrate Palace for 14 May")
        except ConnectionError as error:
            print("raised:", error)

        latest = (await memory.reasoning.list_traces(bob))[0]
        latest = await memory.reasoning.get_trace_with_steps(bob, latest.id)
        call = latest.steps[0].tool_calls[0]
        print(f"{latest.task} -> {latest.outcome} (success={latest.success})")
        print(f"{call.tool_name} [{call.status}] {call.error}")
        # end::failing[]
    finally:
        await memory.close()


asyncio.run(main())
