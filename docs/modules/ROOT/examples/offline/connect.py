import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory

import httpx

from chat import chat
from desk import desk
from neo4j_agent_memory.http_remote import HttpRemote
from neo4j_agent_memory.reference_server import create_app


@asynccontextmanager
async def connect(central):
    with TemporaryDirectory() as folder:
        token = token_urlsafe(32)
        tokens = Path(folder) / "tokens.toml"
        tokens.write_text(f"""[[tokens]]
hash = "sha256:{sha256(token.encode()).hexdigest()}"
principal = {{ id = "support", kind = "agent" }}
team = "care"
grants = [
  {{ space = "org:", permission = "read" }},
  {{ space = "agent:support", permission = "write" }},
  {{ space = "team:care", permission = "read" }},
  {{ space = "user:alice", permission = "write" }},
]
""", encoding="utf-8")
        app = create_app(central, tokens)
        async with HttpRemote("http://desk", token, transport=httpx.ASGITransport(app)) as remote:
            yield remote


async def main() -> None:
    async with desk() as central:
        alice = chat(central, "alice", "support")
        bob = chat(central, "bob", "support")
        await alice.remember([{"role": "user", "content": "Can you replace my broken lid?"}])
        await bob.remember([{"role": "user", "content": "Please resend my invoice."}])

        async with connect(central) as remote:
            identity = await remote.identify()
            print("Agent", identity.agent_id)
            print("Authorized users", list(identity.users))
            print("Same workspace", identity.origin == central.origin)


if __name__ == "__main__":
    asyncio.run(main())
