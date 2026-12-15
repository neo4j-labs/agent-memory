"""Discover typed paths in the database ontology before any messages have been stored."""

import asyncio

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::inspect[]
        from neo4j_agent_memory import database_ontology

        await memory.setup()
        graph = await database_ontology(memory.store)
        if graph is None:
            return

        print("Message.content", graph["nodes"]["Message"]["properties"]["content"]["type"])
        print("Fact also carries", graph["nodes"]["Fact"]["labels"]["implied"])
        paths = [
            (edge["from"]["node"], edge["to"]["node"])
            for edge in graph["relationships"].values()
            if edge["type"] == "HAS_STEP"
        ]
        for source, target in sorted(paths):
            print(source, "->", target)
        # end::inspect[]
    finally:
        await memory.close()


asyncio.run(main())
