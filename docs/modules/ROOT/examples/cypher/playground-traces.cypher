MATCH path = (:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(:ToolCall)-[:INSTANCE_OF]->(:Tool)
RETURN path
