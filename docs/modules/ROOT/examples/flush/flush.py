"""Run the write stages that are on with flush(), see what it did, and see what is pending."""

import asyncio

from neo4j_agent_memory import DistillConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm

# tag::pending-query[]
# Each stage keeps one cursor per conversation in the graph: the last message it processed.
PENDING = """
MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message)
WHERE m.index IS NOT NULL
OPTIONAL MATCH (p:PipelineMeta {id: 'stage:' + $stage + ':' + c.id, workspaceId: ''})
WITH c, p, m
WHERE p IS NULL OR p.throughIndex IS NULL OR m.index > p.throughIndex
   OR (m.index = p.throughIndex AND m.id > p.throughId)
RETURN c.userId AS user, c.id AS conversation, count(m) AS pending, p.failures AS failures
ORDER BY user, conversation
"""
# end::pending-query[]


async def main() -> None:
    config = MemoryConfig(embedding=EMBEDDING, distill=DistillConfig(enabled=True))
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=config)
    await memory.setup()

    alice = Scope("alice", conversation_id="trip-planning")
    bob = Scope("bob", conversation_id="day-trip")
    await memory.remember(alice, [
        {"role": "user", "content": "Our budget for Lisbon is $6,200."},
        {"role": "assistant", "content": "Noted: $6,200 for the trip."},
    ])
    await memory.remember(bob, [
        {"role": "user", "content": "I prefer an aisle seat on the train."},
    ])

    # tag::pending[]
    for row in await memory.store.read(PENDING, {"stage": "distill"}):
        print(row)
    # end::pending[]

    # tag::flush[]
    try:
        result = await memory.flush(alice)
    except ProcessingError as error:
        result = error.result  # what was done; the failed windows are tried again by the next flush()
        for report in result.stages:
            for line in report.failed:
                print("failed:", line)
    for report in result.stages:
        print(report.stage, "| windows:", report.windows, "| model calls:", report.model_calls,
              "| wrote:", dict(sorted(report.written.items())), "| skipped:", list(report.skipped))
    print("passes:", result.passes, "| complete:", result.complete)
    # end::flush[]

    # tag::again[]
    # tag::resume[]
    again = await memory.flush(alice)
    while again.deferred:
        if again.held:
            await asyncio.sleep(1)
        again = await memory.flush(alice)
    # end::resume[]
    print("again: windows", again.stage("distill").windows, "| passes", again.passes)
    print("pending:", await memory.store.read(PENDING, {"stage": "distill"}))
    # end::again[]

    # tag::remainder[]
    rest = await memory.flush()  # no scope: the whole store, including Bob's pending message
    print("rest: windows", rest.stage("distill").windows, "| passes", rest.passes)
    print("pending:", await memory.store.read(PENDING, {"stage": "distill"}))
    # end::remainder[]

    await memory.close()


asyncio.run(main())
