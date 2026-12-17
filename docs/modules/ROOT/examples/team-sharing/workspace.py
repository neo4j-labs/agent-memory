import asyncio

from chat import chat
from desk import desk


async def main() -> None:
    async with desk() as memory:
        for agent in ("support", "billing"):
            bob = chat(memory, "bob", agent)
            [policy] = (await bob.search("refunds", kinds=["fact"])).items()
            [shared] = await bob.lookup(policy.identifier)
            assert shared.space == "org:"
            print(agent, "|", shared.space, "|", policy.text)
            assert not (await bob.search("email", kinds=["preference"])).hits
            assert not (await bob.search("diagnostics", kinds=["fact"])).hits


asyncio.run(main())
