"""Memory's search hits as a neo4j-graphrag retriever. No model is needed.

Run trip_planning.py first: it writes ./memory.rl.
"""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemorySearchRetriever
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

# tag::search[]
with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    retriever = MemorySearchRetriever(memory, Scope("alice"), kinds=["fact", "preference"], top_k=3)
    result = retriever.search(query_text="window seat budget")
    for item in result.items:
        print(item.metadata["kind"], "|", item.content)
    for leg in result.metadata["skipped"]:
        print("skipped:", leg["kind"], leg["leg"], "-", leg["reason"])
# end::search[]
