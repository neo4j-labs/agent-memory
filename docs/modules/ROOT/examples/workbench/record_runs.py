"""Record two runs and inspect their transcripts."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import (
    AgentsConfig, Memory, MemoryConfig, Principal, Scope, SessionContext,
)
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::scope[]
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "trips.rl"), config=config)
        try:
            await memory.setup()
            trip = Scope("alice", "visit", agent_id="planner")
            await memory.runs.start(trip, task="Find a train", kind="travel")
            await memory.short_term.add_message(trip, "user", "When is the train?")
            trace = await memory.reasoning.start_trace(trip, "Check the timetable")
            step = await memory.reasoning.add_step(trip, trace.id, action="Check departures")
            await memory.reasoning.record_tool_call(trip, step.id, "departures", {}, result="09:45")
            await memory.short_term.add_message(
                trip, "assistant", "At 09:45.", after_step_id=step.id, token_count=5,
            )
            run = await memory.runs.complete(trip, outcome="Found a departure", success=True)
            print(run.id, [entry.kind for entry in run.transcript], run.tool_call_count)
            # end::scope[]

            # tag::session[]
            session = memory.session(SessionContext(
                "book", "alice", "planner", memory.origin, Principal("planner", "agent"),
                grants_user_agent("alice", "planner"),
            ))
            await session.runs.start(task="Book a ticket")
            await session.runs.complete(success=False, outcome="Sold out")
            print((await session.runs.get()).outcome)
            # end::session[]
        finally:
            await memory.close()


asyncio.run(main())
