"""Record what the assistant did to book Bob's day trip: a trace, its steps and tool calls, and its end."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    day_trip = Scope("bob", conversation_id="day-trip")

    # tag::start[]
    trace = await memory.reasoning.start_trace(day_trip, "Book two Pena Palace tickets for 12 May")
    # end::start[]

    # tag::failed-call[]
    step = await memory.reasoning.add_step(day_trip, trace.id, thought="Book the tickets", action="book_tickets",
                                           observation="Sold out on 12 May")
    await memory.reasoning.record_tool_call(
        day_trip, step.id, "book_tickets", {"site": "Pena Palace", "day": "12 May", "tickets": 2},
        status="error", error="Sold out on 12 May", duration_ms=95,
    )
    # end::failed-call[]

    # tag::successful-call[]
    step = await memory.reasoning.add_step(day_trip, trace.id, thought="Try the next day", action="book_tickets")
    call = await memory.reasoning.record_tool_call(
        day_trip, step.id, "book_tickets", {"site": "Pena Palace", "day": "13 May", "tickets": 2},
        result={"confirmation": "PP-4410"}, duration_ms=120,
    )
    # end::successful-call[]

    # tag::complete[]
    done = await memory.reasoning.complete_trace(day_trip, trace.id, outcome="Booked 13 May instead", success=True)
    print(done.task, "|", done.outcome, "|", done.success)
    # end::complete[]

    # tag::read[]
    full = await memory.reasoning.get_trace_with_steps(day_trip, trace.id)
    for s in full.steps:
        for c in s.tool_calls:
            print(s.step_number, s.action, c.status, c.arguments["day"], c.result, c.error)
    for stats in await memory.reasoning.get_tool_stats(Scope("bob")):
        print(stats.name, stats.total_calls, stats.failed_calls, stats.success_rate)
    # end::read[]

    # tag::decision[]
    decision = await memory.reasoning.record_decision(
        day_trip,
        chosen="Pena Palace on 13 May",
        alternatives=["Pena Palace on 12 May"],
        reason="12 May was sold out",
        based_on=[call.id],
        trace_id=trace.id,
    )
    print(decision.text)
    print(decision.trace_id == trace.id, decision.conversation_id)
    # end::decision[]

    await memory.close()


asyncio.run(main())
