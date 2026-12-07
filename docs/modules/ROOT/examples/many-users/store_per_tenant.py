"""Give each tenant a store of its own: one Relate file per tenant, opened on first use."""

import asyncio
from pathlib import Path

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


# tag::tenants[]
class TenantMemories:
    """One Memory per tenant, each over its own store file."""

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.memories: dict[str, Memory] = {}
        self.lock = asyncio.Lock()

    async def get(self, tenant: str) -> Memory:
        async with self.lock:  # two requests for a new tenant must not both open its file
            if tenant not in self.memories:
                if not tenant.isidentifier():  # the tenant names a file: never pass it unchecked
                    raise ValueError(f"not a tenant name: {tenant!r}")
                memory = Memory(await RelateStore.open(self.directory / f"{tenant}.rl"))
                await memory.setup()
                self.memories[tenant] = memory
            return self.memories[tenant]

    async def close(self) -> None:
        for memory in self.memories.values():
            await memory.close()
        self.memories.clear()
# end::tenants[]


async def main() -> None:
    tenants = TenantMemories("./tenants")
    try:
        # tag::use[]
        travel = await tenants.get("travel_agency")
        hotel = await tenants.get("hotel_chain")
        await travel.remember(Scope("alice", conversation_id="trip-planning"),
                              [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
        # The same user id in another tenant is another user, in another file:
        found = await hotel.search("Lisbon hotel", Scope("alice"))
        print("hotel_chain sees", len(found.hits), "hit(s);", "files:", sorted(p.name for p in Path("./tenants").iterdir()))
        # end::use[]
    finally:
        await tenants.close()


asyncio.run(main())
