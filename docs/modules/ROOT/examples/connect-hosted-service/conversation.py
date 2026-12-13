"""Exercise the hosted client using simulated responses, without network access."""

import asyncio
import json

import httpx

from neo4j_agent_memory import MemoryClient, Scope


def respond(request):
    if request.url.path.endswith("/messages/bulk"):
        [message] = json.loads(request.content)["messages"]
        return httpx.Response(201, json={"messages": [dict(message, id="m1")]})
    return httpx.Response(200, json={"id": "chat", "userId": "sam"})


async def main():
    transport = httpx.MockTransport(respond)
    async with MemoryClient("https://example.test", "example-only", transport=transport) as client:
        chat = await client.short_term.create_conversation(user_id="sam")
        scope = Scope("sam", conversation_id=chat.id)
        api = client.api()
        [message] = await api.remember(scope, [{"role": "user", "content": "Find an afternoon train."}])
        print(chat.id, message.id, message.content)


asyncio.run(main())
