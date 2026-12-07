"""What the synchronous wrapper wraps: printed from the objects, so it is what your installed version has.

Run trip_planning.py first: it writes ./memory.rl.
"""

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    # tag::wrapped[]
    for name in ("short_term", "long_term", "reasoning", "retention"):
        namespace = getattr(memory, name)
        methods = sorted(key for key in vars(namespace) if not key.startswith("_"))
        print(f"{name}: {', '.join(methods)}")

    # Other attributes of the wrapped Memory are passed through as they are.
    print("read_only:", memory.read_only, "| store:", type(memory.store).__name__)
    # end::wrapped[]
