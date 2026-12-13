"""Review a possible duplicate in the shared graph."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from models import llm

from neo4j_agent_memory import AgentsConfig, ExtractConfig, Memory, MemoryConfig, ResolveConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(
        agents=AgentsConfig(enabled=True),
        extract=ExtractConfig(enabled=True),
        resolve=ResolveConfig(enabled=True),
    )
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "trips.rl"), config=config, llm=llm)
        try:
            await memory.setup()
            workspace = Scope.workspace()
            await memory.agents.create(workspace, "planner", name="Trip planner")
            for trip, station in [("outbound", "Oriente Station"), ("return", "Oriente Stn")]:
                chat = Scope("alice", trip, agent_id="planner")
                await memory.remember(chat, [{"role": "user", "content": f"Take me to {station}."}])
                await memory.flush(chat)

            pairs = await memory.review.pending(workspace, min_similarity=0.78)
            if not pairs:
                print("No pairs to review")
                return
            pair = pairs[0]
            print(pair.source_name, pair.entity_type)
            print(pair.target_name, pair.target_type)
            print("Similarity", round(pair.similarity, 2), "Evidence", pair.evidence)
            print("Enter confirm or reject. Press Enter to leave the pair pending.")
            choice = input().strip()
            if choice not in ("confirm", "reject"):
                return
            decision = await memory.review.decide(workspace, pair.id, choice, by="editor")
            print(decision.status, decision.decided_by)
            print("Pending", (await memory.review.counts(workspace))["pending"])

            if decision.status != "confirmed":
                return
            print("Enter undo to reverse the merge or press Enter to keep it.")
            if input().strip() == "undo":
                for entity_id in (pair.source_id, pair.target_id):
                    entity = await memory.long_term.get_entity(workspace, entity_id)
                    if entity.merged_into in (pair.source_id, pair.target_id):
                        await memory.review.unmerge(workspace, entity.id, by="editor")
                        break
                history = await memory.review.history(workspace)
                print("After undo", next(item.status for item in history if item.id == pair.id))
        finally:
            await memory.close()


asyncio.run(main())
