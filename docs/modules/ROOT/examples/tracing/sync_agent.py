"""The decorator on a plain function, over the synchronous wrapper.

Run agent.py first: it writes ./memory.rl.
"""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory.tracing import tool, traced


# tag::sync[]
@tool
def train_times(origin: str, destination: str) -> list[str]:
    return ["09:11", "09:51"]


with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    @traced(memory, scope=Scope("bob", conversation_id="day-trip"), task="Find a morning train to Sintra")
    def first_train() -> str:
        return f"Take the {train_times('Lisbon Rossio', 'Sintra')[0]} from Rossio."

    print(first_train())
    for trace in memory.reasoning.list_traces(Scope("bob")):
        print(f"{trace.task} -> {trace.outcome} (success={trace.success})")
# end::sync[]
