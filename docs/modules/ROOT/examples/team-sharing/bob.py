import asyncio

from chat import chat
from desk import desk


async def main() -> None:
    async with desk() as memory:
        bob = chat(memory, "bob", "support")
        [fact] = (await bob.search("escalations", kinds=["fact"])).items()
        assert fact.text == "Escalations go to the duty manager"
        print("Bob |", fact.text)
        preferences = (await bob.search("email", kinds=["preference"])).items()
        assert preferences == []
        print("Bob | Email preferences", preferences)


asyncio.run(main())
