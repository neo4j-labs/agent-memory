"""Record each run of an agent function as a trace, with the decorator.

Writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tracing import tool, traced


# tag::tools[]
class SoldOut(Exception):
    pass


async def find_tickets(site: str, day: str) -> list[str]:
    return [day, "13 May"] if day == "12 May" else [day]


async def book_tickets(site: str, day: str, tickets: int) -> dict:
    if day == "12 May":
        raise SoldOut(f"{site} is sold out on {day}")
    return {"site": site, "day": day, "tickets": tickets, "confirmation": "PP-4471"}


@tool(record_arguments=False, record_result=False)  # card details are not stored
async def pay(card_number: str, amount: float) -> str:
    return "paid"


find_tickets, book_tickets = tool.all([find_tickets, book_tickets])
# end::tools[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()

        # tag::traced[]
        @traced(
            memory,
            scope=lambda request, *, user, conversation: Scope(user, conversation_id=conversation),
            success=lambda answer: answer.startswith("Booked"),
        )
        async def plan_day_trip(request: str, *, user: str, conversation: str) -> str:
            for day in await find_tickets("Pena Palace", "12 May"):
                try:
                    booking = await book_tickets("Pena Palace", day, 2)
                except SoldOut:
                    continue
                await pay("4111 1111 1111 1111", 40.0)
                return f"Booked two tickets for Pena Palace on {booking['day']} ({booking['confirmation']})."
            return "No tickets left."

        answer = await plan_day_trip("Book Pena Palace in Sintra for 12 May", user="bob", conversation="day-trip")
        # end::traced[]
        print(answer)

        # tag::read[]
        bob = Scope("bob", conversation_id="day-trip")
        trace = (await memory.reasoning.list_traces(bob))[0]
        trace = await memory.reasoning.get_trace_with_steps(bob, trace.id)
        print(f"task: {trace.task}\noutcome: {trace.outcome}\nsuccess: {trace.success}")
        for step in trace.steps:
            for call in step.tool_calls:
                print(f"step {step.step_number}: {call.tool_name} [{call.status}] "
                      f"arguments={call.arguments} result={call.result} error={call.error}")
        # end::read[]
    finally:
        await memory.close()


asyncio.run(main())
