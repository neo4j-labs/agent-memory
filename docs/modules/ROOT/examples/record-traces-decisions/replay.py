"""Record a run with ids and times of your own, then send the same calls again, as a retry would."""

import asyncio
from datetime import datetime, timedelta, timezone

from neo4j_agent_memory import IdConflictError, Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    museum = Scope("bob", conversation_id="museum-visit")
    started = datetime(2026, 5, 12, 9, 30, tzinfo=timezone.utc)

    # tag::record[]
    async def record_run():
        reasoning = memory.reasoning
        trace = await reasoning.start_trace(museum, "Book the tile museum", trace_id="run-17", started_at=started)
        step = await reasoning.add_step(museum, trace.id, action="book_tickets", step_id="run-17-step-1",
                                        created_at=started)
        await reasoning.record_tool_call(museum, step.id, "book_tickets", {"site": "Tile Museum"},
                                         result={"confirmation": "TM-88"}, tool_call_id="run-17-call-1",
                                         created_at=started + timedelta(seconds=2))
        return await reasoning.complete_trace(museum, trace.id, outcome="Booked", success=True,
                                              completed_at=started + timedelta(minutes=1))

    first = await record_run()
    again = await record_run()  # a retry of the whole run: nothing is written
    print(first == again, len(await memory.reasoning.list_traces(museum)), again.started_at.isoformat())
    # end::record[]

    # tag::conflict[]
    try:
        await memory.reasoning.start_trace(museum, "Book the azulejo museum", trace_id="run-17")
    except IdConflictError as error:
        print(type(error).__name__, "|", error)
    # end::conflict[]

    await memory.close()


asyncio.run(main())
