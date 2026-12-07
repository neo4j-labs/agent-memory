MATCH (n {userId: 'alice'})
WHERE n.conversationId IS NULL AND NOT n:Conversation
RETURN labels(n) AS labels, coalesce(n.name, n.text) AS item
ORDER BY labels, item
