import asyncio

from chat import chat
from pull import cache


async def main() -> None:
    async with cache() as local:
        alice = chat(local, "alice", "support")
        await alice.remember([{"role": "assistant", "content": "I'll send a replacement lid."}])
        saved = await alice.short_term.get_conversation()
        print("Local conversation", [message.content for message in saved.messages])
        pending = await local.outbox.pending()
        print("Pending", [(entry.seq, entry.op) for entry in pending])


asyncio.run(main())
