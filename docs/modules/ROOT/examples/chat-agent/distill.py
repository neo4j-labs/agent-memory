"""Switch on the distill write stage, run it, and chat again with its statements in the context."""

import asyncio

from neo4j_agent_memory import ContextConfig, DistillConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from chat import chat
from models import EMBEDDING, embedder, llm

# tag::config[]
CONFIG = MemoryConfig(
    embedding=EMBEDDING,
    distill=DistillConfig(enabled=True),
    context=ContextConfig(statements=True),
)
# end::config[]


async def main() -> None:
    # tag::flush[]
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=CONFIG)
    await memory.setup()
    result = await memory.flush()
    report = result.stage("distill")
    print("distill:", report.windows, "windows,", report.model_calls, "model calls, wrote", report.written)

    found = await memory.search("budget trip", Scope("alice"), kinds=["fact", "preference"])
    for hit in found.hits:  # a Fact has .text; a Preference has .preference
        print(" ", hit.kind, "|", hit.item.preference if hit.kind == "preference" else hit.item.text)
    await memory.close()
    # end::flush[]

    # tag::ask[]
    print()
    await chat("next-day", ["How much can we spend on the trip?"], CONFIG)
    # end::ask[]


asyncio.run(main())
