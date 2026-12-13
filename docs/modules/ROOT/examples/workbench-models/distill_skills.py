"""Distil two runs, review a draft and check recall as publication changes."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from models import llm

from neo4j_agent_memory import AgentsConfig, Memory, MemoryConfig, Scope, engine
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "trips.rl"), config=config, llm=llm)
        try:
            await memory.setup()
            workspace = Scope.workspace()
            agent = Scope.agent("planner")
            await memory.agents.create(workspace, "planner", name="Trip planner")
            trips = {"outbound": "Porto", "return": "Lisbon"}
            for trip, city in trips.items():
                chat = Scope("alice", trip, agent_id="planner")
                trace = await memory.reasoning.start_trace(chat, f"Find a train to {city}")
                step = await memory.reasoning.add_step(chat, trace.id, action="Check departures")
                await memory.reasoning.record_tool_call(
                    chat, step.id, "departures", {"city": city}, result="09:45", status="success",
                )
                await memory.reasoning.complete_trace(chat, trace.id, success=True)
                await memory.runs.complete(chat, success=True)

            skills = memory.skills
            job = await skills.distill(agent, conversation_ids=list(trips), name="check-departures")
            await engine.run_stage(memory, "skills", agent, [job.id])
            job = await skills.job(agent, job.id)
            if not job.skill_id:
                print("No draft", job.stage, job.error)
                return

            limited = await skills.get(agent, job.skill_id)
            print("Agent sees draft steps", bool(limited.steps))
            draft = await skills.get(workspace, job.skill_id)
            print(draft.name, draft.description)
            for instruction in draft.steps:
                print("Step", instruction)
            sources = []
            for trace_id in draft.grounding:
                source = await memory.reasoning.get_trace_with_steps(workspace, trace_id)
                if source is None:
                    print("Source unavailable")
                    return
                sources.append((source.task, [step.action for step in source.steps]))
            for task, actions in sorted(sources):
                print("Evidence", task, actions)
            print("Coverage", draft.coverage)
            print("Warnings", draft.quality_warnings)
            print("Enter publish to share the reviewed skill with the workspace.")
            if input().strip() != "publish":
                return

            shared = await skills.publish(workspace, draft.id, audience="workspace", by="editor")
            print(shared.status, shared.space, shared.published_by)
            print("Recall hits", len(await skills.recall(agent, "departures")))
            withdrawn = await skills.unpublish(workspace, draft.id, by="editor")
            print(withdrawn.status, withdrawn.space)
            print("Recall hits", len(await skills.recall(agent, "departures")))
        finally:
            await memory.close()


asyncio.run(main())
