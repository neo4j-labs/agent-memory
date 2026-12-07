from importlib.metadata import version

import relate  # noqa: F401  the embedded graph database, installed by the relate extra

from neo4j_agent_memory import Memory, Scope  # noqa: F401

print("neo4j-agent-memory", version("neo4j-agent-memory"))
