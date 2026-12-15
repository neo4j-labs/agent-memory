MATCH (trace:ReasoningTrace {userId: 'alice'})-[:HAS_STEP]->(step:AgentStep)
RETURN trace.task AS task, step.stepNumber AS position, step.actionTaken AS action
ORDER BY task, position
