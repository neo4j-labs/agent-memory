import asyncio

from chat import chat
from desk import desk
from neo4j_agent_memory import Principal, SessionContext
from neo4j_agent_memory.spaces import grants_workspace


async def main() -> None:
    async with desk() as memory:
        billing = chat(memory, "bob", "billing")
        policy = await billing.long_term.add_fact("Refunds", "take", "five business days", level="agent")
        await memory.flush()

        reviewer = memory.session(SessionContext(
            session_id="review", user_id="", agent_id="", origin=memory.origin,
            principal=Principal("pat", "human"), grants=grants_workspace(),
        ))
        proposals = await reviewer.review.pending(kind="promotion")
        print("Pending promotions", len(proposals))
        [proposal] = [row for row in proposals if row.item_id == policy.id]
        print("Proposed for", proposal.target_space, "|", proposal.text)
        print("Type promote to approve the refund policy.")
        if input().strip() != "promote":
            return
        await reviewer.review.decide(proposal.id, "promote", reason="Checked the refund policy")
        [shared] = await reviewer.lookup(policy.identifier)
        assert shared.space == "org:"
        print("Published in", shared.space, "|", shared.item.text)


asyncio.run(main())
