MATCH (t:ReasoningTrace {userId: 'alice'})
MATCH path = (t)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(:ToolCall)-[:INSTANCE_OF]->(:Tool)
RETURN path
