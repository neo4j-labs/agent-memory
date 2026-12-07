MATCH (t:ReasoningTrace {userId: 'bob'})-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(c:ToolCall)
RETURN t.task AS task, t.success AS success, s.stepNumber AS step, s.userId AS stepUserId,
       c.toolName AS tool, c.status AS status, c.error AS error
ORDER BY step
