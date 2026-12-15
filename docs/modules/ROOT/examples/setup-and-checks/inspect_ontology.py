"""Discover paths in the database ontology before storing any messages."""

import asyncio

from neo4j_agent_memory import Memory, database_ontology
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        graph = await database_ontology(memory.store)
        if graph is None:
            raise RuntimeError("No database ontology is installed")

        print("Message.content", graph["nodes"]["Message"]["properties"]["content"]["type"])
        print("Fact also carries", graph["nodes"]["Fact"]["labels"]["implied"])
        paths = [
            (edge["from"]["node"], edge["to"]["node"])
            for edge in graph["relationships"].values()
            if edge["type"] == "HAS_STEP"
        ]
        for source, target in sorted(paths):
            print(source, "->", target)
    finally:
        await memory.close()


asyncio.run(main())
