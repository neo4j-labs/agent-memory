"""Give Memory an LLM, which the write stages that are on call when flush() runs them."""

import asyncio

from neo4j_agent_memory import ConfigError, DistillConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm

MESSAGES = [
    {"role": "user", "content": "Our budget for Lisbon is $6,200."},
    {"role": "user", "content": "I always take a window seat."},
]


async def main() -> None:
    config = MemoryConfig(embedding=EMBEDDING, distill=DistillConfig(enabled=True))
    chat = Scope("alice", conversation_id="trip-planning")

    # tag::missing[]
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, config=config)
    await memory.setup()
    await memory.remember(chat, MESSAGES)  # remember() never calls the LLM
    try:
        await memory.flush()
    except ConfigError as error:
        print("ConfigError:", error)
    await memory.close()
    # end::missing[]

    # tag::llm[]
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=config)
    await memory.setup()
    result = await memory.flush()
    print(result.stage("distill").written)
    await memory.close()
    # end::llm[]

    # tag::mapping[]
    # One entry per model, keyed by the model's name; each stage names its entry in <stage>.model.
    per_stage = config.with_values({"distill.model": llm.model_name})
    memory = Memory(await RelateStore.open("./per-stage.rl"), embedder=embedder,
                    llm={llm.model_name: llm}, config=per_stage)
    await memory.setup()
    await memory.remember(chat, MESSAGES)
    print((await memory.flush()).stage("distill").written)
    await memory.close()
    # end::mapping[]


asyncio.run(main())
