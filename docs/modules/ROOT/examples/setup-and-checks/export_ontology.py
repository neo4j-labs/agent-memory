"""Save the installed ontology without changing the database."""

import asyncio
import json
from pathlib import Path

from neo4j_agent_memory import database_ontology
from neo4j_agent_memory.stores import GraphStore, RelateStore


async def export_ontology(store: GraphStore, destination: Path) -> None:
    graph = await database_ontology(store)
    if graph is None:
        raise RuntimeError("No database ontology is installed")

    with destination.open("x", encoding="utf-8") as output:
        json.dump(graph, output, indent=2, ensure_ascii=False)
    print("Saved database ontology to", destination)


async def main() -> None:
    store = await RelateStore.open("./memory.rl", read_only=True)
    try:
        await export_ontology(store, Path("memory-ontology.json"))
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
