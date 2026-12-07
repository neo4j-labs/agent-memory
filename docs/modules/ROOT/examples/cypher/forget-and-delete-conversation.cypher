MATCH (n {userId: 'alice'})
WHERE n.conversationId = 'restaurants' OR (n:Conversation AND n.id = 'restaurants')
RETURN labels(n) AS labels, coalesce(n.content, n.text, n.id) AS item
ORDER BY labels, item
