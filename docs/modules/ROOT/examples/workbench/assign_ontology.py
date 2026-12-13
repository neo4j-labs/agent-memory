"""Pin an agent to an ontology revision while the workspace default advances."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import AgentsConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "trips.rl"), config=config)
        try:
            await memory.setup()
            workspace = Scope.workspace()
            agent = Scope.agent("planner")
            await memory.agents.create(workspace, "planner", name="Trip planner")

            ontologies = memory.ontologies
            schema = {"node_types": [{"label": "Station"}]}
            rail = await ontologies.create(
                workspace, "rail", name="Rail", source="template", schema=json.dumps(schema),
            )
            await ontologies.assign(workspace, "planner", rail.latest_revision.id)
            await ontologies.set_default(workspace, "rail")

            schema["node_types"].append({"label": "Route"})
            updated = await ontologies.revise(workspace, "rail", json.dumps(schema))
            history = await ontologies.revisions(workspace, "rail")
            print("Revisions", [r.revision for r in history])
            current = await ontologies.get(workspace, "rail")
            if current.workspace_default:
                print("Workspace default", current.latest_revision.revision)
            pinned = await ontologies.get(agent, "rail")
            print("Planner", pinned.latest_revision.revision)

            await ontologies.assign(workspace, "planner", updated.id)
            moved = await ontologies.get(agent, "rail")
            print("Planner after reassignment", moved.latest_revision.revision)
        finally:
            await memory.close()


asyncio.run(main())
