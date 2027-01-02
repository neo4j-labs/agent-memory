import asyncio
import os
from contextlib import asynccontextmanager
from getpass import getpass

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.http_remote import HttpRemote
from neo4j_agent_memory.stores import RelateStore


@asynccontextmanager
async def open_desk():
    port = int(os.getenv("DOCS_SERVER_PORT", "8000"))
    endpoint = f"http://127.0.0.1:{port}"
    async with HttpRemote(endpoint, api_key=getpass("Agent token: ")) as remote:
        info = await remote.identify()
        print("Agent", info.agent_id, "users", list(info.users))
        assert info.agent_id == "desk"
        config = MemoryConfig().with_values({
            "agents.enabled": True,
            "local.enabled": True,
            "outbox.enabled": True,
            "embedding.model": info.embedding_model,
            "embedding.dimensions": info.embedding_dimensions,
        })
        async with Memory(await RelateStore.open("desk.rl"), config=config) as cache:
            await cache.setup()
            yield cache, remote


async def main():
    async with open_desk() as (cache, remote):
        selection = await cache.slices.pull(remote, users=["sam"])
        print("Pulled", list(selection.spaces))

        # These two calls work offline.
        chat = Scope("sam", "visit", agent_id="desk", team_id="red")
        await cache.remember(chat, [{"role": "user", "content": "Two tickets, please."}])
        print("Pending before push", [entry.op for entry in await cache.outbox.pending()])

        report = await cache.outbox.push(remote)
        print("Applied", report.applied, "duplicate", report.duplicate,
              "rejected", report.rejected, "blocked", report.blocked)
        print("Pending after push", len(await cache.outbox.pending()))


if __name__ == "__main__":
    asyncio.run(main())
