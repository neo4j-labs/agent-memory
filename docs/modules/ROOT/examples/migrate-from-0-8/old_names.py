"""What code written for version 0.8 meets when 1.0 is installed: the names that are gone,
the modules that are gone, and a name that still imports but means something else."""

import importlib

# tag::names[]
for name in ["MemoryClient", "MemorySettings", "connect", "NamsSettings"]:
    try:
        exec(f"from neo4j_agent_memory import {name}")
    except ImportError as error:
        print(f"from neo4j_agent_memory import {name}: {type(error).__name__}")
# end::names[]

# tag::modules[]
for module in ["neo4j_agent_memory.integrations.langchain", "neo4j_agent_memory.mcp", "neo4j_agent_memory.nams"]:
    try:
        importlib.import_module(module)
    except ImportError as error:
        print(f"import {module}: {type(error).__name__}")
# end::modules[]

# tag::same-name[]
from neo4j_agent_memory import EmbeddingConfig  # imports: 1.0 has a class of this name

try:
    EmbeddingConfig(provider="openai", model="text-embedding-3-small")  # 0.8's fields
except TypeError as error:
    print("EmbeddingConfig(provider=...):", error)
print(EmbeddingConfig(model="text-embedding-3-small", dimensions=1536))  # 1.0's fields
# end::same-name[]
