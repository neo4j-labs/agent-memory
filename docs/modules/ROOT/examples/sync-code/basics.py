"""Use the memory from synchronous code, with no event loop of your own.

Run trip_planning.py first: it writes ./memory.rl.
"""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

# tag::open[]
with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    memory.setup()
    # end::open[]
    # tag::calls[]
    alice = Scope("alice")
    memory.remember(Scope("alice", conversation_id="restaurants"),
                    [{"role": "user", "content": "Book us a table at Prado on Friday."}])

    for hit in memory.search("Prado", alice, kinds=["message"]).hits:
        print(hit.kind, "|", hit.item.content)

    lisbon = memory.long_term.get_entity_by_name(alice, "Lisbon")
    print(lisbon.name, "-", lisbon.description)

    for trace in memory.reasoning.list_traces(alice):
        print(trace.task, "->", trace.outcome)
    # end::calls[]
    print(memory)

print(memory)
