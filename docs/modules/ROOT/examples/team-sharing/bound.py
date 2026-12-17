import asyncio

from chat import chat
from desk import desk


async def main() -> None:
    async with desk() as memory:
        alice = chat(memory, "alice", "support")
        bob = chat(memory, "bob", "support")
        fact = await alice.long_term.add_fact("This ticket", "needs", "diagnostics", level="agent")
        [private] = await alice.lookup(fact.identifier)
        assert private.space == "agent:support"
        print("Alice |", private.space, "|", private.item.text)

        results = (await bob.search("diagnostics", kinds=["fact"])).items()
        assert results == []
        print("Bob | Diagnostics results", results)


asyncio.run(main())
