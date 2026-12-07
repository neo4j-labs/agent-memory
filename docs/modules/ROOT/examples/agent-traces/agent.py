import asyncio
import time

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

from tools import book_hotel, search_hotels


# tag::call-tool[]
async def call_tool(memory, scope, step, tool, **arguments):
    """Run one tool and record the call on the step, whether it succeeds or not."""
    started = time.monotonic()
    try:
        result = tool(**arguments)
    except TimeoutError as error:
        call = await memory.reasoning.record_tool_call(
            scope, step.id, tool.__name__, arguments, status="timeout", error=str(error),
            duration_ms=round((time.monotonic() - started) * 1000),
        )
        print(f"  step {step.step_number}: {call.tool_name} -> {call.status}: {call.error}")
        return call, None
    call = await memory.reasoning.record_tool_call(
        scope, step.id, tool.__name__, arguments, result=result,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    print(f"  step {step.step_number}: {call.tool_name} -> {call.status}")
    return call, result
# end::call-tool[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    chat = Scope("alice", conversation_id="hotel-booking")

    # tag::start[]
    request = "Find us a hotel in Lisbon near the river, under $200 a night, for five nights."
    await memory.remember(chat, [{"id": "hotel-1", "role": "user", "content": request}])
    trace = await memory.reasoning.start_trace(chat, request)
    print("trace started:", trace.task)
    # end::start[]

    # tag::steps[]
    step = await memory.reasoning.add_step(chat, trace.id, thought="Look for hotels under $200", action="search_hotels")
    search_call, hotels = await call_tool(memory, chat, step, search_hotels, city="Lisbon", max_price=200)

    chosen = next(hotel["name"] for hotel in hotels if hotel["by_the_river"])
    others = [hotel["name"] for hotel in hotels if hotel["name"] != chosen]
    step = await memory.reasoning.add_step(chat, trace.id, thought=f"Book {chosen}, the one by the river", action="book_hotel")
    _, booking = await call_tool(memory, chat, step, book_hotel, hotel=chosen, nights=5)

    if booking is None:
        step = await memory.reasoning.add_step(
            chat, trace.id, thought="The booking timed out; try once more", action="book_hotel",
            observation="the first attempt timed out",
        )
        _, booking = await call_tool(memory, chat, step, book_hotel, hotel=chosen, nights=5)
    # end::steps[]

    # tag::finish[]
    trace = await memory.reasoning.complete_trace(
        chat, trace.id, outcome=f"Booked {chosen}, confirmation {booking['confirmation']}", success=True,
    )
    print("trace completed:", trace.outcome)

    hotel = await memory.long_term.add_entity(Scope("alice"), chosen, "organization", description="Hotel in Lisbon")
    decision = await memory.reasoning.record_decision(
        chat, chosen=chosen, alternatives=others, reason="it is by the river and under budget",
        based_on=[search_call.id], entities=[hotel.id], trace_id=trace.id,
    )
    print("decision:", decision.text)

    reply = f"I booked {chosen} for five nights. Your confirmation is {booking['confirmation']}."
    await memory.remember(chat, [{"id": "hotel-2", "role": "assistant", "content": reply}])
    # end::finish[]

    await memory.close()


asyncio.run(main())
