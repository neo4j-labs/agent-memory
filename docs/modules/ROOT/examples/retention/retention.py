"""Switch retention on, let flush() demote and archive old messages, and see what it did."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

# tag::config[]
CONFIG = MemoryConfig().with_values({
    "retention.enabled": True,
    "retention.by_age": True,
    "retention.demote_after_days": 30,
    "retention.archive_after_days": 90,
    "context.retention": "apply",  # context() leaves archived items out
})
# end::config[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"), config=CONFIG)
    try:
        # tag::flush[]
        result = await memory.flush()
        for report in result.stages:
            print(report.stage, dict(sorted(report.written.items())), "- model calls:", report.model_calls)
        # end::flush[]

        # tag::audit[]
        items = await memory.retention.archived(Scope("alice"))  # archived and demoted, by default
        for item in sorted(items, key=lambda item: (item.state, item.touched_at)):
            print(item.state, item.reason, item.kind, "in", item.conversation_id, "- last touched", item.touched_at.date())
        # end::audit[]

        # tag::context[]
        context = await memory.context("Lisbon budget", Scope("alice"))
        print(context.text)
        # end::context[]
    finally:
        await memory.close()


asyncio.run(main())
