"""Read a trace back with its steps and tool calls, on the trip-planning memory.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::trace[]
        bob = Scope("bob")
        latest = (await memory.reasoning.list_traces(bob, limit=1))[0]
        trace = await memory.reasoning.get_trace_with_steps(bob, latest.id)
        print(trace.task, "| success:", trace.success, "|", trace.outcome)
        for step in trace.steps:
            print(step.step_number, step.action, "|", step.observation)
            for call in step.tool_calls:
                print("  ", call.tool_name, call.status, call.error)
        # end::trace[]
    finally:
        await memory.close()


asyncio.run(main())
