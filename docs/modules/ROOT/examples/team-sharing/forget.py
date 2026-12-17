import asyncio

from chat import chat
from desk import desk
from neo4j_agent_memory import NotFoundError, Scope


async def main() -> None:
    async with desk() as memory:
        alice = chat(memory, "alice", "support")
        bob = chat(memory, "bob", "support")
        [preference] = (await alice.search("email", kinds=["preference"])).items()
        [ticket] = (await alice.search("diagnostics", kinds=["fact"])).items()
        [team] = (await bob.search("escalations", kinds=["fact"])).items()
        [policy] = (await bob.search("refunds", kinds=["fact"])).items()

        await memory.forget(Scope("alice"))

        conversation = await alice.short_term.get_conversation()
        assert conversation is None
        print("Alice's conversation", conversation)
        for session, label, item in [
            (alice, "Personal preference", preference),
            (alice, "Bound ticket", ticket),
            (bob, "Team fact", team),
        ]:
            try:
                await session.lookup(item.identifier)
            except NotFoundError:
                print(label, "gone")
            else:
                raise AssertionError(f"{label} still visible")

        [shared] = await bob.lookup(policy.identifier)
        assert shared.space == "org:"
        print("Bob still sees", shared.space, "|", shared.item.text)


asyncio.run(main())
