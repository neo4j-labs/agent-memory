"""The traces the capability recorded for the runs of tools.py: one per run, one step per tool call."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::trace[]
        scope = Scope("alice", conversation_id="lisbon-restaurants")
        for summary in reversed(await memory.reasoning.list_traces(scope)):  # oldest first
            trace = await memory.reasoning.get_trace_with_steps(scope, summary.id)
            print(f"trace: {trace.task!r} -> {trace.outcome!r}, success={trace.success}")
            for step in trace.steps:
                for call in step.tool_calls:
                    print(f"  step {step.step_number}: {call.tool_name} {call.arguments} {call.status}")
        # end::trace[]
    finally:
        await memory.close()


asyncio.run(main())
