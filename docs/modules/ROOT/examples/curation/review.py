"""Review a museum opening notice in a disposable store."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import (
    AgentsConfig, CurationConfig, Memory, MemoryConfig, Principal, Scope, SessionContext,
)
from neo4j_agent_memory.spaces import grants_workspace
from neo4j_agent_memory.stores import RelateStore


def redact(text: str) -> str:
    return text.replace(" (case 123)", "")


async def main() -> None:
    config = MemoryConfig(
        agents=AgentsConfig(enabled=True),
        curation=CurationConfig(enabled=True, redact=redact),
    )
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "museum.rl"), config=config)
        try:
            await memory.setup()
            chat = Scope("alice", "visit", agent_id="guide")
            notice = await memory.long_term.add_fact(
                chat, "Harbor Museum", "opens_at", "nine (case 123)", level="agent",
            )
            await memory.flush()

            reviewer = memory.session(SessionContext(
                "desk", "", "", memory.origin, Principal("pat", "human"),
                grants_workspace(), team_id="visitors",
            ))
            [row] = await reviewer.review.pending(kind="promotion")
            print(row.item_kind, row.text)
            print("Target", row.target_space, "Source runs", row.inputs["runs"])
            print("Blocked", *row.inputs["blocked"])
            print("Enter team, workspace or reject. Press Enter to defer.")
            choice = input().strip()
            if choice == "reject":
                await reviewer.review.decide(row.id, "reject", reason="Unverified hours")
                return
            if choice not in ("team", "workspace"):
                return

            await reviewer.review.decide(row.id, "promote", level=choice, reason="Timetable checked")
            [shared] = await reviewer.lookup(notice.identifier)
            print(shared.space, shared.item.text, "New revision", shared.rev != notice.rev)
            if choice == "team":
                print("Enter workspace to share more widely. Press Enter to stop.")
                if input().strip() != "workspace":
                    return
                await reviewer.curation.promote([row.item_id])
                [published] = await reviewer.lookup(notice.identifier)
                print(published.space, published.item.text)
                await reviewer.curation.demote([row.item_id], reason="Limit to visitor services")
                [returned] = await reviewer.lookup(notice.identifier)
                print("Back in", returned.space)

            await reviewer.curation.demote([row.item_id], reason="Seasonal hours changed")
            [private] = await reviewer.lookup(notice.identifier)
            print("Back in", private.space, private.item.text)
        finally:
            await memory.close()


asyncio.run(main())
