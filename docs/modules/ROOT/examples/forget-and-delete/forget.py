"""Forget one conversation, then a whole user, and check what is left."""

import asyncio

from neo4j_agent_memory import Memory, NotFoundError, Scope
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
        # tag::revision[]
        scope = Scope("alice")
        decision = await memory.reasoning.record_decision(scope, chosen="take the train")
        updated = await memory.reasoning.set_decision_outcome(scope, decision.id, "arrived")
        await memory.forget_memory(scope, decision.identifier, rev=decision.rev, reason="error")
        current, = await memory.lookup(scope, decision.identifier)
        assert current.rev == updated.rev
        await memory.forget_memory(scope, decision.identifier, reason="user_request")
        try:
            await memory.lookup(scope, decision.identifier)
        except NotFoundError:
            pass
        else:
            raise AssertionError("A forgotten decision was returned")
        # end::revision[]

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
