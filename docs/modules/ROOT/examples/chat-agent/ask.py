"""Come back in a new conversation and ask about the first one."""

import asyncio

from neo4j_agent_memory import MemoryConfig

from chat import chat
from models import EMBEDDING

asyncio.run(chat("next-day", ["How much can we spend on the trip?"], MemoryConfig(embedding=EMBEDDING)))
