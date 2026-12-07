"""Write and read Alice's, Bob's and the shared memory with the scope each call takes."""

import asyncio

from neo4j_agent_memory import Memory, Scope, ScopeError
from neo4j_agent_memory.stores import RelateStore


def texts(result):
    return sorted(hit.item.text if hit.kind == "fact" else hit.item.content for hit in result.hits)


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()

        # tag::write[]
        alice = Scope("alice")  # a user: user-level memory, such as preferences
        alice_trip = Scope("alice", conversation_id="trip-planning")  # a user and one of their conversations
        bob_day_trip = Scope("bob", conversation_id="day-trip")
        shared = Scope("")  # no user: memory that belongs to nobody in particular

        await memory.remember(alice_trip, [{"role": "user", "content": "Our budget for Lisbon is $6,200."}])
        await memory.remember(bob_day_trip, [{"role": "user", "content": "Book Pena Palace for 13 May, within budget."}])
        await memory.long_term.add_fact(alice_trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
        await memory.long_term.add_preference(alice, "travel", "Prefers window seats")
        await memory.long_term.add_fact(shared, "Lisbon Card", "INCLUDES", "free public transport in Lisbon")
        # end::write[]

        # tag::read[]
        print("alice:", texts(await memory.search("budget Lisbon", alice, kinds=["message", "fact"])))
        print("bob:  ", texts(await memory.search("budget Lisbon", Scope("bob"), kinds=["message", "fact"])))
        print("shared:", texts(await memory.search("budget Lisbon", shared, kinds=["message", "fact"])))
        # end::read[]

        # tag::conversation-ids[]
        try:  # conversation ids are not per user: Bob cannot write into Alice's "trip-planning"
            await memory.remember(Scope("bob", conversation_id="trip-planning"), [{"role": "user", "content": "Hi"}])
        except ScopeError:
            print("refused: conversation 'trip-planning' belongs to another user")
        # end::conversation-ids[]

        # tag::needs-conversation[]
        try:
            await memory.remember(alice, [{"role": "user", "content": "Hi"}])
        except ValueError as error:
            print("refused:", error)
        # end::needs-conversation[]
    finally:
        await memory.close()


asyncio.run(main())
