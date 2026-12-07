MATCH (n)
RETURN labels(n) AS labels, n.userId AS userId, n.conversationId AS conversationId, count(*) AS nodes
ORDER BY nodes DESC, labels, conversationId
