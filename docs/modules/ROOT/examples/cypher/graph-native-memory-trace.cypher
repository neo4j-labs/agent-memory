MATCH (c:Conversation {userId: 'alice', id: 'trip-planning'})-[:HAS_TRACE]->(t:ReasoningTrace)
MATCH (t)-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(call:ToolCall)
OPTIONAL MATCH (d:Decision {traceId: t.id})
RETURN s.stepNumber AS step, s.reasoning AS thought, call.toolName AS tool, call.status AS status, d.chosen AS decided
ORDER BY step
