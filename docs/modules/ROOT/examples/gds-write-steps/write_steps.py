"""Run once on an empty Neo4j database with Graph Data Science."""

import asyncio
import json
import os

from models import EMBEDDING, embedder, llm

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import Neo4jStore


async def main() -> None:
    config = MemoryConfig(embedding=EMBEDDING).with_values({
        "extract.enabled": True,
        "resolve.enabled": True,
        "resolve.structure": True,
        "resolve.structure_weight": 0.05,
        "resolve.structure_rerun_fraction": 0.25,
        "resolve.clusters": True,
        "resolve.node_similarity": True,
        "distill.enabled": True,
        "reconcile.enabled": True,
        "reconcile.candidates": "knn",
        "reconcile.slot_candidates": 0,
        "learn.enabled": True,
        "learn.grouping": "gds",
        "learn.min_traces": 3,
    })
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    memory = Memory(store, embedder=embedder, config=config, llm=llm)
    try:
        await memory.setup()
        alice = Scope("alice")
        chat = Scope("alice", "rail-pass")
        await memory.remember(chat, [
            {"role": "user", "content": "Lisbon Oriente Station appears as Lisbon Oriente Stop on my ticket."},
            {"role": "user", "content": "Show departures for Lisbon Oriente Station and Lisbon Oriente Stop."},
            {"role": "user", "content": "The app also lists Lisbon Oriente Stn."},
            {"role": "user", "content": "My monthly train budget is 100 euros."},
            {"role": "user", "content": "My monthly train budget is now 150 euros."},
        ])
        result = await memory.flush(alice)
        for name, keys in [
            ("resolve", ["reviews"]),
            ("entity_structure", ["vectors"]),
            ("node_similarity", ["pairs"]),
            ("resolve_structure", ["components", "pairs", "reviews"]),
        ]:
            report = result.stage(name)
            print(name, {key: report.written.get(key, 0) for key in keys})

        for pair in await memory.review.pending(alice):
            methods = sorted(item["method"] for item in json.loads(pair.evidence or "[]"))
            if "cluster" in methods:
                print("Review", sorted([pair.source_name, pair.target_name]), methods)

        links = await store.read(
            "MATCH (a:Statement {userId: $user})-[r:SUPERSEDED_BY]->(b:Statement) "
            "RETURN a.text AS earlier, b.text AS later, r.lane AS lane ORDER BY earlier, later",
            {"user": alice.user_id},
        )
        for link in links:
            print(link["earlier"], "->", link["later"], "lane", link["lane"])

        await memory.long_term.add_entity(alice, "Porto", "location")
        again = await memory.flush(alice)
        for name in ("entity_structure", "node_similarity", "resolve_structure"):
            counts = again.stage(name).written
            print(name, "users_current", counts.get("users_current", 0), "users_run", counts.get("users_run", 0))

        for city in ("Porto", "Coimbra", "Faro"):
            trip = Scope("alice", f"train-{city}")
            trace = await memory.reasoning.start_trace(trip, "Find the next train from Lisbon")
            step = await memory.reasoning.add_step(trip, trace.id, action="Check departures")
            await memory.reasoning.record_tool_call(
                trip, step.id, "departures", {"destination": city}, result="09:45", status="success",
            )
            await memory.reasoning.complete_trace(trip, trace.id, success=True)
        learned = await memory.learn(alice)
        counts = learned.stage("learn").written
        print("learn", "families", counts.get("families", 0), "skills", counts.get("skills", 0))
    finally:
        await memory.close()


asyncio.run(main())
