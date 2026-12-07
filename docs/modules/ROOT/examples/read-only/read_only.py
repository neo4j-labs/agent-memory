"""Open a memory read-only: reads work, and every write is refused, by the library and by the engine."""

import asyncio

from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::open[]
    memory = Memory(await RelateStore.open("./memory.rl", read_only=True))
    # end::open[]
    try:
        # tag::read[]
        print("read-only:", memory.read_only)  # because the store is
        status = await memory.setup()  # checks the schema and writes nothing
        print("schema:", status.action)
        result = await memory.search("budget", Scope("alice"))
        print("search:", len(result.hits), "hits")
        context = await memory.context("What is Alice's budget?", Scope("alice"))
        print("context:", len(context.text), "characters")
        # end::read[]

        # tag::refused[]
        chat = Scope("alice", conversation_id="trip-planning")
        for name, call in [
            ("remember", memory.remember(chat, [{"role": "user", "content": "Make it $7,000."}])),
            ("add_fact", memory.long_term.add_fact(chat, "Alice", "HAS_BUDGET", "$7,000")),
            ("forget", memory.forget(chat)),
            ("flush", memory.flush()),
            ("store.write", memory.store.write("CREATE (:Note {text: 'hello'})", {})),
        ]:
            try:
                await call
            except ReadOnlyError as error:
                print(f"{name}: refused ({error})")
        # end::refused[]

        # tag::engine[]
        try:
            await memory.store.read("CREATE (:Note {text: 'hello'}) RETURN 1 AS x", {})
        except Exception as error:  # the engine's own error, not the library's
            print(f"store.read: refused by the engine ({type(error).__name__}: {error})")
        # end::engine[]
    finally:
        await memory.close()


asyncio.run(main())
