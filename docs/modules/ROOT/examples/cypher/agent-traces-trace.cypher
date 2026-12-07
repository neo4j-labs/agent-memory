MATCH (t:ReasoningTrace {userId: 'alice'})
MATCH path = (t)-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(:ToolCall)-[:INSTANCE_OF]->(:Tool)
RETURN path
ORDER BY s.stepNumber
