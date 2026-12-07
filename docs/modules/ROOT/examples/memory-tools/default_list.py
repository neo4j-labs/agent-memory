"""Which tools the default list offers: MEMORY_TOOLS, less memory_recall_traces over a memory
with no embedder. Save one of the provider files as models.py."""

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory.tools import MEMORY_TOOLS, memory_tools

from models import EMBEDDING, embedder

scope = Scope("alice", conversation_id="trip-planning")


def names(tools):
    return [tool.get_name() for tool in tools]


# tag::default-list[]
with SyncMemory(Memory(RelateStore(":memory:"))) as plain:
    print("no embedder, default:", names(memory_tools(plain, scope)))
    print("no embedder, named:  ", names(memory_tools(plain, scope, include=MEMORY_TOOLS)))

with SyncMemory(Memory(RelateStore(":memory:"), embedder, MemoryConfig(embedding=EMBEDDING))) as embedded:
    print("embedder, default:   ", names(memory_tools(embedded, scope)))
# end::default-list[]
