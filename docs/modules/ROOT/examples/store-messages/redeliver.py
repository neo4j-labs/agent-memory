"""Send the same messages twice: without ids they are stored twice, with ids once."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::without-ids[]
    day_trip = Scope("bob", conversation_id="day-trip")
    turns = [
        {"role": "user", "content": "Can you book Pena Palace in Sintra for 12 May?"},
        {"role": "assistant", "content": "Pena Palace is sold out on 12 May."},
    ]
    await memory.remember(day_trip, turns)
    await memory.remember(day_trip, turns)  # a retry after a timeout, say
    conversation = await memory.short_term.get_conversation(day_trip)
    print("without ids:", conversation.message_count, "messages")
    # end::without-ids[]

    # tag::with-ids[]
    trains = Scope("bob", conversation_id="trains")
    turns = [
        {"id": "bob-trains-1", "role": "user", "content": "I prefer an aisle seat on the train."},
        {"id": "bob-trains-2", "role": "assistant", "content": "Noted: aisle seats on trains."},
    ]
    await memory.remember(trains, turns)
    await memory.remember(trains, turns)
    conversation = await memory.short_term.get_conversation(trains)
    print("with ids:", conversation.message_count, "messages")
    # end::with-ids[]

    await memory.close()


asyncio.run(main())
