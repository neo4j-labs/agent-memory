import asyncio

from chat import chat
from desk import desk
from neo4j_agent_memory.spaces import grants_team_writer


async def main() -> None:
    async with desk() as memory:
        alice = chat(memory, "alice", "support", extra=grants_team_writer("care"))
        fact = await alice.long_term.add_fact("Escalations", "go to", "the duty manager", level="team")
        [shared] = await alice.lookup(fact.identifier)
        assert shared.space == "team:care"
        print(shared.space, "|", shared.item.text)


asyncio.run(main())
