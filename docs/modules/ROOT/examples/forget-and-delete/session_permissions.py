"""Compare a session and a program scope on the same workspace entity."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import (
    AgentsConfig, Memory, MemoryConfig, NotFoundError, Principal, Scope, SessionContext, VisibilityError,
)
from neo4j_agent_memory.spaces import grants_user
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        async with Memory(await RelateStore.open(Path(folder) / "workspace.rl"), config=config) as memory:
            await memory.setup()
            alice = Scope("alice")
            city = await memory.long_term.add_entity(alice, "Bristol", "City")
            session = memory.session(SessionContext(
                "trip", "alice", "", memory.origin, Principal("alice", "human"), grants_user("alice"),
            ))
            [visible] = await session.lookup(city.identifier)
            print("Alice can read", visible.item.name, "in", visible.space)
            try:
                await session.forget_memory(city.identifier, reason="error")
            except VisibilityError as error:
                print("The session raised", type(error).__name__, "for", error.permission, "on", error.space)

            await memory.forget_memory(alice, city.identifier, reason="error")
            try:
                await memory.lookup(alice, city.identifier)
            except NotFoundError:
                print("The program deleted the workspace entity.")


asyncio.run(main())
