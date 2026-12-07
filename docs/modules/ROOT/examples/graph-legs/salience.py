"""Compute salience with the `degree` method, which runs on every store, then let the
`salience` feature leg reorder what the context's other legs found.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::step[]
    config = MemoryConfig().with_values({
        "salience.enabled": True,  # the step flush() runs; method "degree" by default
        "context.statements": True,
        "context.salience": True,  # the feature leg that reads the scores
        "context.fusion": "rrf",  # a feature leg needs reciprocal rank fusion
    })
    memory = Memory(await RelateStore.open("./memory.rl"), config=config)
    await memory.setup()

    result = await memory.flush()
    report = result.stage("salience")
    print(report.stage, report.written)
    # end::step[]

    # tag::leg[]
    print()
    context = await memory.context("What is our Lisbon budget?", Scope("alice"))
    for report in context.legs:
        if report.leg == "salience":
            print(report.kind, report.leg, report.status, report.hits)
    # end::leg[]

    await memory.close()


asyncio.run(main())
