"""Copy one user's conversation to the agent's local store."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import Memory, MemoryConfig, Principal, Scope, SessionContext
from neo4j_agent_memory.slices import SliceBudget
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.stores import RelateStore


async def main():
    config = MemoryConfig().with_values({"agents.enabled": True})
    with TemporaryDirectory() as folder:
        root = Path(folder)
        server = Memory(await RelateStore.open(root / "shared.rl"), config=config)
        cache = Memory(await RelateStore.open(root / "cache.rl"),
                       config=config.with_values({"local.enabled": True}))
        try:
            await server.setup()
            await cache.setup()
            conversation = Scope("mia", "visit", agent_id="guide")
            await server.remember(conversation, [{"role": "user", "content": "Book the morning tour."}])
            key = SessionContext("export", "", "guide", server.origin, Principal("guide", "agent"),
                                 grants_user_agent("mia", "guide"))
            path = root / "tour.jsonl"
            await server.session(key).slices.export(
                path=path, users=["mia"], budget=SliceBudget(max_items=200, max_bytes=2_000_000)
            )
            result = await cache.slices.apply(path)
            print(result.agent_id, result.users)
            local = SessionContext("visit", "mia", "guide", cache.origin, Principal("guide", "agent"),
                                   grants_user_agent("mia", "guide"))
            saved = await cache.session(local).short_term.get_conversation()
            print(saved.messages[0].content)
            print("Slice file still present", path.exists())
        finally:
            await cache.close()
            await server.close()


asyncio.run(main())
