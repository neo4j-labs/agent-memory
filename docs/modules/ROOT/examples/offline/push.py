import asyncio

from chat import chat
from connect import connect
from desk import desk
from pull import cache


async def main() -> None:
    async with desk() as central, cache() as local:
        alice = chat(central, "alice", "support")
        before = await alice.short_term.get_conversation()
        print("Central messages before push", len(before.messages))

        async with connect(central) as remote:
            report = await local.outbox.push(remote)
        print("Applied", report.applied, "rejected", report.rejected, "blocked", report.blocked)
        print("Pending", len(await local.outbox.pending()))

        after = await alice.short_term.get_conversation()
        print("Central conversation", [message.content for message in after.messages])


asyncio.run(main())
