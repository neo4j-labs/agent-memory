"""Memory as a LangChain retriever: the assembled context, or search hits, as documents."""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory_langchain import MemoryRetriever

with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    # tag::context[]
    retriever = MemoryRetriever(memory=memory, scope=Scope("alice"))
    for document in retriever.invoke("What is our budget?"):
        print(document.metadata["section"], document.metadata["kind"], "|", document.page_content)
    # end::context[]

    # tag::search[]
    retriever = MemoryRetriever(memory=memory, scope=Scope("alice"), mode="search", k=2)
    for document in retriever.invoke("Lisbon budget"):
        print(document.metadata["kind"], document.metadata["legs"], "|", document.page_content)
    # end::search[]
