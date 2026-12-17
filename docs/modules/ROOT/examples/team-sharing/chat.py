import asyncio

from desk import desk
from neo4j_agent_memory import Principal, SessionContext
from neo4j_agent_memory.spaces import grants_user_agent


def chat(memory, user, agent, extra=()):
    return memory.session(SessionContext(
        session_id=f"{agent}-{user}", user_id=user, agent_id=agent, team_id="care",
        origin=memory.origin, principal=Principal(agent, "agent"),
        grants=grants_user_agent(user, agent, team="care") + extra,
    ))


async def main() -> None:
    async with desk() as memory:
        alice = chat(memory, "alice", "support")
        await alice.remember([
            {"role": "user", "content": "Please send updates by email."},
            {"role": "assistant", "content": "I'll use email for updates."},
        ])
        await alice.long_term.add_preference("contact", "Prefers email")
        [preference] = (await alice.search("email", kinds=["preference"])).items()
        print("Alice |", preference.preference)


if __name__ == "__main__":
    asyncio.run(main())
