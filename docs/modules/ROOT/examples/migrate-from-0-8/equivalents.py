"""The calls a 0.8 application makes most often, written for 1.0: open a memory, store messages,
store a preference, a fact and two related entities, search, assemble context, record a trace."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::open[]
    memory = Memory(await RelateStore.open("./memory.rl"))  # or Neo4jStore.connect(uri, auth, database=...)
    await memory.setup()
    # end::open[]
    try:
        # tag::messages[]
        alice = Scope("alice")
        chat = Scope("alice", conversation_id="trip-planning")  # 0.8's session_id
        await memory.remember(chat, [
            {"role": "user", "content": "I'm planning a trip to Lisbon in May. Our budget is $6,200."},
            {"role": "assistant", "content": "Lisbon in May, with a budget of $6,200. Flights first?"},
        ])
        conversation = await memory.short_term.get_conversation(chat)
        print(len(conversation.messages), "messages in", conversation.id)
        # end::messages[]

        # tag::long-term[]
        await memory.long_term.add_preference(alice, "travel", "Prefers window seats")
        await memory.long_term.add_fact(alice, "Alice", "budget_is", "$6,200")
        lisbon = await memory.long_term.add_entity(alice, "Lisbon", "location")
        portugal = await memory.long_term.add_entity(alice, "Portugal", "location")
        await memory.long_term.add_relationship(alice, lisbon.id, portugal.id, "LOCATED_IN")
        # end::long-term[]

        # tag::search[]
        result = await memory.long_term.search_preferences(alice, "window seats")
        for hit in result.hits:  # a SearchResult, not a list of preferences
            print(hit.kind, hit.legs, "|", hit.item.preference)
        found = await memory.search("budget", chat, kinds=["message", "fact"])
        for hit in found.hits:
            print(hit.kind, "|", hit.item.content if hit.kind == "message" else hit.item.text)
        # end::search[]

        # tag::context[]
        context = await memory.context("What is the budget for Lisbon?", chat)
        print([section.name for section in context.sections])  # by default, message excerpts only
        print(context.text)  # a Context object; its text goes into the prompt
        # end::context[]

        # tag::trace[]
        trace = await memory.reasoning.start_trace(chat, "Find flights to Lisbon")
        step = await memory.reasoning.add_step(chat, trace.id, thought="Search TAP flights first")
        await memory.reasoning.record_tool_call(chat, step.id, "search_flights", {"to": "LIS"},
                                                result={"found": 3})
        await memory.reasoning.complete_trace(chat, trace.id, outcome="Found 3 flights", success=True)
        done = await memory.reasoning.get_trace_with_steps(chat, trace.id)
        print(done.task, "|", done.success, "|", len(done.steps), "step")
        # end::trace[]
    finally:
        await memory.close()


asyncio.run(main())
