"""Who closes what: the wrapper closes the memory it owns, unless told not to."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

# tag::not-owned[]
memory = Memory(RelateStore("./shared.rl"))
try:
    wrapper = SyncMemory(memory, owns_memory=False)
    try:
        wrapper.setup()
        wrapper.remember(Scope("bob", conversation_id="day-trip"),
                         [{"role": "user", "content": "Is the train to Sintra direct?"}])
    finally:
        wrapper.close()  # stops the wrapper's loop and thread; the memory stays open

    # On Relate, the memory is yours to use from your own event loop once the wrapper is closed.
    found = asyncio.run(memory.search("train", Scope("bob"), kinds=["message"]))
    print(found.hits[0].item.content)
finally:
    asyncio.run(memory.close())
# end::not-owned[]
