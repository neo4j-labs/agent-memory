MATCH (n)
WHERE n.userId = 'alice'
   OR (n:AgentStep AND EXISTS { (:ReasoningTrace {userId: 'alice'})-[:HAS_STEP]->(n) })
   OR (n:ToolCall AND EXISTS { (:ReasoningTrace {userId: 'alice'})-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(n) })
   OR (n:Tool AND EXISTS { (:ReasoningTrace {userId: 'alice'})-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(:ToolCall)-[:INSTANCE_OF]->(n) })
WITH n, CASE
  WHEN n:Conversation THEN n.id = 'restaurants'
  ELSE coalesce(n.conversationId = 'restaurants', false)
END AS goes
RETURN labels(n) AS labels, goes AS removedWithRestaurants, count(*) AS nodes
ORDER BY removedWithRestaurants DESC, nodes DESC, labels
