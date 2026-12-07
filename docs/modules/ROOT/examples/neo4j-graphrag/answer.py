"""Answer a question from memory with neo4j-graphrag's GraphRAG.

Run trip_planning.py first: it writes ./memory.rl. Save one of the provider files as models.py.
"""

from neo4j_graphrag.generation import GraphRAG

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemoryContextRetriever
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

from models import llm

# tag::answer[]
with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    retriever = MemoryContextRetriever(memory, Scope("alice"), token_budget=400)
    rag = GraphRAG(retriever=retriever, llm=llm)
    result = rag.search(query_text="Where are we staying in Lisbon?", return_context=True)
    print(result.answer)
    for item in result.retriever_result.items:
        print(f"[{item.metadata['section']}/{item.metadata['kind']}] {item.content}")
# end::answer[]
