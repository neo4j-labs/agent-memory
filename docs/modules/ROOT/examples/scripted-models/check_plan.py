import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding


async def check_plan():
    llm = ScriptedLLM(slots=[(r"on the (\w+) plan", "Northwind", "plan")])
    config = MemoryConfig(embedding=scripted_embedding()).with_values({"distill.enabled": True})
    async with Memory(await RelateStore.open(":memory:"), config=config,
                      embedder=ScriptedEmbedder(), llm=llm) as memory:
        await memory.setup()
        scope = Scope("alice", conversation_id="billing")
        await memory.remember(scope, [{"role": "user", "content": "Northwind is on the Premium plan."}])
        await memory.flush()
        assert llm.calls["Distilled"] == 1
        facts = await memory.long_term.search_facts(Scope("alice"), "plan")
        fact, = (hit.item for hit in facts.hits)
        assert (fact.subject, fact.predicate, fact.object) == ("Northwind", "plan", "Premium")
        print(fact.text)


asyncio.run(check_plan())
