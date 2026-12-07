import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")

    # tag::precedents[]
    result = await memory.reasoning.get_precedents(alice, "Which hotel by the river did we choose?")
    for hit in result.hits:
        decision = hit.item
        print("chosen:", decision.chosen)
        print("over:", list(decision.alternatives))
        print("because:", decision.reason)
        trace = await memory.reasoning.get_trace_with_steps(alice, decision.trace_id)
        print("in the trace for:", trace.task)
    # end::precedents[]

    await memory.close()


asyncio.run(main())
