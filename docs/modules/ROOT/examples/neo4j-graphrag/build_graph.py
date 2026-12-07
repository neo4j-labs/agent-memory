"""Build entities and relationships into memory from text, with neo4j-graphrag's knowledge-graph components.

Run trip_planning.py first: it writes ./memory.rl. Save one of the provider files as models.py.
"""

import asyncio

from neo4j_graphrag.components.entity_relation_extractor import LLMEntityRelationExtractor
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.pipeline import Pipeline

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemoryEntityResolver, MemoryKGWriter
from neo4j_agent_memory.stores import RelateStore

from models import llm

TEXT = (
    "Bob loves the custard tarts at Pasteis de Belem, a bakery in Belem, by the river in Lisbon. "
    "He flies there with TAP Portugal."
)


async def count_entities(memory: Memory) -> int:
    rows = await memory.store.read("MATCH (e:Entity {userId: 'alice'}) RETURN count(e) AS n", {})
    return rows[0]["n"]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::pipeline[]
        alice = Scope("alice")  # a user, with no conversation: the entities are the user's
        pipe = Pipeline()
        pipe.add_component(FixedSizeSplitter(chunk_size=2000, chunk_overlap=0), "splitter")
        pipe.add_component(
            LLMEntityRelationExtractor(llm, create_lexical_graph=False, use_structured_output=True), "extractor")
        pipe.add_component(MemoryKGWriter(memory, alice), "writer")
        pipe.connect("splitter", "extractor", input_config={"chunks": "splitter"})
        pipe.connect("extractor", "writer", input_config={"graph": "extractor"})

        before = await count_entities(memory)
        result = await pipe.run({"splitter": {"text": TEXT}})
        written = result.result["writer"]["metadata"]
        print(written["statistics"])
        print("skipped:", written["skipped"])
        print("Alice's entities:", before, "before,", await count_entities(memory), "after")
        # end::pipeline[]

        # tag::resolve[]
        resolver = MemoryEntityResolver(memory, alice)
        stats = await resolver.run(entity_ids=written["entity_ids"])
        print(stats)
        print("written:", resolver.last_report.written)
        # end::resolve[]

        # tag::check[]
        rows = await memory.store.read(
            "MATCH (a:Entity {userId: 'alice'})-[r:SAME_AS]->(b:Entity) "
            "RETURN a.name AS a, b.name AS b, r.status AS status ORDER BY a", {})
        for row in rows:
            print(f"{row['a']} SAME_AS {row['b']}: {row['status']}")
        # end::check[]
    finally:
        await memory.close()


asyncio.run(main())
