import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")

    # tag::list[]
    traces = await memory.reasoning.list_traces(alice)
    for trace in traces:
        print(f"{trace.task} | success: {trace.success} | {trace.outcome}")
    # end::list[]

    # tag::steps[]
    print()
    trace = await memory.reasoning.get_trace_with_steps(alice, traces[0].id)
    for step in trace.steps:
        print(f"step {step.step_number}: {step.thought}")
        for call in step.tool_calls:
            print(f"  {call.tool_name}({call.arguments}) -> {call.status}: {call.result or call.error}")
    # end::steps[]

    # tag::stats[]
    print()
    for tool in await memory.reasoning.get_tool_stats(alice):
        print(f"{tool.name}: calls {tool.total_calls}, succeeded {tool.successful_calls}, failed {tool.failed_calls}")
    # end::stats[]

    # tag::search[]
    print()
    result = await memory.search("hotel near the river", alice, kinds=["trace"])
    print(len(result.hits), "hits")
    for leg in result.legs:
        print(f"{leg.leg} leg {leg.status}: {leg.reason}")
    # end::search[]

    await memory.close()


asyncio.run(main())
