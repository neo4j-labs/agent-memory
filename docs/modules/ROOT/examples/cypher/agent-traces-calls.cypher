MATCH (t:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(c:ToolCall)
RETURN t.userId AS user, t.task AS task, t.success AS success,
       s.stepNumber AS step, c.toolName AS tool, c.status AS status, c.error AS error
ORDER BY user, step
