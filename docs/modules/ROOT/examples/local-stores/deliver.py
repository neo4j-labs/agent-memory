"""Replay an offline message against a second store in this process."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import Memory, MemoryConfig, Principal, Scope
from neo4j_agent_memory.outbox import apply
from neo4j_agent_memory.remote import API_REVISION, LIBRARY_VERSION, RemoteInfo
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.stores import RelateStore


class LocalServer:
    """The server supplies the principal and grants independently of the client."""

    def __init__(self, memory, team=None):
        self.memory = memory
        self.agent = Principal("guide", "agent")
        self.team = team
        self.grants = grants_user_agent("mia", "guide", team)

    async def identify(self):
        embedding = self.memory.config.embedding
        return RemoteInfo(LIBRARY_VERSION, API_REVISION, 2, embedding.model, embedding.dimensions,
                          self.memory.origin, self.agent.id, ("mia",))

    async def pull(self, request, target):
        return await self.memory.slices.export(
            self.agent.id, principal=self.agent, grants=self.grants,
            path=target, users=request.users, pinned=request.pinned,
            personal_vectors=request.personal_vectors, budget=request.budget,
        )

    async def push(self, entries):
        return await apply(self.memory, self.agent, self.grants, entries, team_id=self.team)


async def main():
    settings = MemoryConfig().with_values({"agents.enabled": True})
    offline = settings.with_values({"local.enabled": True, "outbox.enabled": True})
    with TemporaryDirectory() as folder:
        root = Path(folder)
        server = Memory(await RelateStore.open(root / "server.rl"), config=settings)
        cache = Memory(await RelateStore.open(root / "cache.rl"), config=offline)
        try:
            await server.setup()
            await cache.setup()
            remote = LocalServer(server)
            await cache.slices.pull(remote, users=["mia"])
            visit = Scope("mia", "visit", agent_id="guide")
            await cache.remember(visit, [{"role": "user", "content": "Two tickets, please."}])
            place = await cache.long_term.add_entity(visit, "Harbor Museum", "organization",
                                                     description="Morning tours")
            queued = await cache.outbox.pending()
            print("Pending before push", [(entry.seq, entry.op) for entry in queued])
            report = await cache.outbox.push(remote)
            print("Applied", report.applied)
            print("Pending after push", len(await cache.outbox.pending()))
            for entry in report.failures:
                print(entry.id, entry.op, entry.error)
            saved = await server.short_term.get_conversation(visit)
            print(saved.messages[0].content)
            [remote_place] = await server.lookup(visit, place.identifier)
            print(remote_place.item.name, remote_place.rev == place.rev)
        finally:
            await cache.close()
            await server.close()


if __name__ == "__main__":
    asyncio.run(main())
