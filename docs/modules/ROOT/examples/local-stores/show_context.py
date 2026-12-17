"""Read the same local slice with the default and expanded context sections."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from deliver import LocalServer
from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main():
    settings = MemoryConfig().with_values({"agents.enabled": True})
    online = settings.with_values({"curation.direct_writes": True})
    offline = settings.with_values({"local.enabled": True})
    visit = Scope("mia", "visit", agent_id="guide", team_id="tours")
    question = "When do Harbor Museum tours start?"

    with TemporaryDirectory() as folder:
        root = Path(folder)
        async with Memory(await RelateStore.open(root / "server.rl"), config=online) as server:
            await server.setup()
            await server.remember(visit, [{"role": "user", "content": "Book Harbor Museum tickets."}])
            await server.long_term.add_preference(visit, "tours", "Prefer mornings")
            await server.long_term.add_fact(visit, "Harbor Museum tours", "start at", "ten", level="team")
            await server.long_term.add_fact(visit, "Harbor Museum", "opens at", "nine", level="workspace")
            await server.long_term.add_entity(visit, "Harbor Museum", "Place", description="On the pier")

            remote = LocalServer(server, team="tours")
            async with Memory(await RelateStore.open(root / "cache.rl"), config=offline) as cache:
                await cache.setup()
                await cache.slices.pull(remote, users=["mia"])
                context = await cache.context(question, visit)
                print("Default", [section.name for section in context.sections])

        expanded = offline.with_values({
            "context.instructions": True,
            "context.statements": True,
            "context.entities": True,
        })
        async with Memory(await RelateStore.open(root / "cache.rl"), config=expanded) as cache:
            await cache.setup()
            context = await cache.context(question, visit)
            print("Expanded", [section.name for section in context.sections])
            print(context.text)


asyncio.run(main())
