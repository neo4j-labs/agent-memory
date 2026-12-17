import asyncio
from contextlib import asynccontextmanager

from chat import chat
from connect import connect
from desk import desk
from neo4j_agent_memory import Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore


@asynccontextmanager
async def cache():
    config = MemoryConfig().with_values({
        "agents.enabled": True,
        "local.enabled": True,
        "outbox.enabled": True,
    })
    async with Memory(await RelateStore.open("cache.rl"), config=config) as local:
        await local.setup()
        yield local


async def main() -> None:
    async with desk() as central, cache() as local:
        async with connect(central) as remote:
            info = await local.slices.pull(remote, users=["alice"])
        print("Slice", info.agent_id, list(info.users))
        print("Spaces", sorted(info.spaces))
        print("Lifetime", (info.expires_at - info.issued_at).days, "days")

        query = "MATCH (m:Message) RETURN m.space AS space ORDER BY space"
        for name, memory in [("Central", central), ("Local", local)]:
            rows = await memory.store.read(query, {})
            print(name, "messages", [row["space"] for row in rows])

        alice = chat(local, "alice", "support")
        saved = await alice.short_term.get_conversation()
        print("Alice asked", saved.messages[0].content)


if __name__ == "__main__":
    asyncio.run(main())
