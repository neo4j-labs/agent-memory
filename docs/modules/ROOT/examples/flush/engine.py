"""Run and reset one write stage, and run one after-pass analysis, with neo4j_agent_memory.engine."""

import asyncio

from neo4j_agent_memory import DistillConfig, Memory, MemoryConfig, SalienceConfig, Scope, engine
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm


async def main() -> None:
    config = MemoryConfig(
        embedding=EMBEDDING,
        distill=DistillConfig(enabled=True),
        salience=SalienceConfig(enabled=True),
    )
    memory = Memory(await RelateStore.open("./engine.rl"), embedder=embedder, llm=llm, config=config)
    await memory.setup()
    chat = Scope("alice", conversation_id="trip-planning")
    await memory.remember(chat, [
        {"id": "budget", "role": "user", "content": "Our budget for Lisbon is $6,200."},
        {"id": "seat", "role": "user", "content": "I always take a window seat."},
    ])
    await memory.flush(chat)  # make a distill cursor and the first salience analysis
    await memory.remember(chat, [
        {"id": "train", "role": "user", "content": "The train leaves at 9."},
    ])

    # tag::run-stage[]
    report = await engine.run_stage(memory, "distill", chat, ["train"])
    print("run_stage:", report.stage, "| windows:", report.windows,
          "| model calls:", report.model_calls, "| wrote:", report.written)
    # end::run-stage[]

    # tag::reset-stage[]
    deleted = await engine.reset_stage(memory, "distill", chat)
    print("reset_stage: cursors deleted:", deleted)
    # end::reset-stage[]

    # tag::run-analysis[]
    analysis = await engine.run_analysis(memory, "salience", Scope("alice"))
    print("run_analysis:", analysis.stage, "| wrote:", analysis.written)
    current = await engine.run_analysis(memory, "salience", Scope("alice"))
    print("run_analysis again:", current.written)
    # end::run-analysis[]

    await memory.close()


asyncio.run(main())
