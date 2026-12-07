MATCH (n {userId: 'alice', conversationId: 'restaurants'})
RETURN labels(n) AS labels, coalesce(n.content, n.text) AS text
ORDER BY labels, text
