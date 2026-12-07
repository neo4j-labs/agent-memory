"""Build every Scope from your application's own identity of the user, and refuse a missing one."""

import asyncio
import uuid

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tools import call_tool


# tag::guard[]
def user_scope(user_id: str | None, conversation_id: str | None = None) -> Scope:
    """The scope of one signed-in user. user_id comes from your authentication,
    never from the model or from text the user typed."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise PermissionError("no signed-in user: refusing to build a scope")  # never fall back to Scope("")
    return Scope(user_id, conversation_id=conversation_id)


def new_conversation_id(user_id: str) -> str:
    """Conversation ids are shared by every user of a store: make them unguessable."""
    return f"{user_id}:{uuid.uuid4()}"
# end::guard[]


async def main() -> None:
    memory = Memory(await RelateStore.open(":memory:"))
    try:
        await memory.setup()

        # tag::missing[]
        print("Scope('') is accepted, as the shared scope:", Scope("").shared)
        try:
            user_scope(None)
        except PermissionError as error:
            print("refused:", error)
        # end::missing[]

        # tag::tools[]
        signed_in = "alice"  # from your session or token, not from the request body
        scope = user_scope(signed_in, new_conversation_id(signed_in))
        # The model chooses the arguments; the scope is bound here, and no argument can change it.
        result = await call_tool(memory, scope, "memory_search", {"query": "Lisbon", "user_id": "bob"})
        print(result)
        # end::tools[]
    finally:
        await memory.close()


asyncio.run(main())
