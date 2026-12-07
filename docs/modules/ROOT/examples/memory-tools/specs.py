"""The memory tools' definitions, framework-neutral: a name, a description and a JSON Schema each."""

import json

from neo4j_agent_memory.tools import MEMORY_TOOLS, REASONING_TOOLS, TOOL_SPECS

# tag::specs[]
print("default:", ", ".join(MEMORY_TOOLS))
print("opt-in: ", ", ".join(REASONING_TOOLS))

# One definition in the shape OpenAI's Chat Completions API takes; other APIs take the same three fields.
spec = TOOL_SPECS["memory_search"]
definition = {"type": "function", "function": dict(spec)}
print(json.dumps(definition, indent=2))
# end::specs[]
