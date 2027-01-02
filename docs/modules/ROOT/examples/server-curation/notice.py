"""Check the server in process and review a notice in its workspace."""

from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory

import httpx

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.reference_server import create_app


async def review_notice(server: Memory, curator: Memory) -> None:
    with TemporaryDirectory() as folder:
        token = token_urlsafe(32)
        tokens = Path(folder) / "tokens.toml"
        tokens.write_text(f"""[[tokens]]
hash = "sha256:{sha256(token.encode()).hexdigest()}"
principal = {{ id = "desk", kind = "agent" }}
grants = [{{ space = "org:", permission = "read" }}]
""", encoding="utf-8")
        app = create_app(server, tokens)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            response = await client.get("/v1/meta", headers={"Authorization": f"Bearer {token}"})
            response.raise_for_status()
            print("Same workspace", response.json()["origin"] == curator.origin)

        # Seed an agent fact directly in the disposable workspace.
        visit = Scope("sam", "visit", agent_id="guide")
        await server.long_term.add_fact(visit, "Harbor Museum", "opens_at", "nine", level="agent")

        await curator.flush()
        workspace = Scope.workspace()
        [row] = await curator.review.pending(workspace, kind="promotion")
        print(row.status, row.text)
        decision = await curator.review.decide(
            workspace, row.id, "reject", by="pat", reason="Hours unverified",
        )
        print(decision.status, decision.reason)
