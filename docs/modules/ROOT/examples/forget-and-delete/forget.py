"""Forget one conversation, then a whole user, and check what is left."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

# tag::count[]
COUNT = "MATCH (n {userId: $user}) RETURN labels(n) AS labels, count(*) AS nodes ORDER BY nodes DESC, labels"


async def what_is_left(memory: Memory, user: str) -> dict:
    rows = await memory.store.read(COUNT, {"user": user})
    return {":".join(row["labels"]): row["nodes"] for row in rows}
# end::count[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        print("alice before:", await what_is_left(memory, "alice"))

        # tag::conversation[]
        await memory.forget(Scope("alice", conversation_id="restaurants"))
        print("alice after forgetting 'restaurants':", await what_is_left(memory, "alice"))
        # end::conversation[]

        # tag::user[]
        await memory.forget(Scope("alice"))
        print("alice after forgetting the user:", await what_is_left(memory, "alice"))
        print("bob:", await what_is_left(memory, "bob"))
        # end::user[]
    finally:
        await memory.close()


asyncio.run(main())
