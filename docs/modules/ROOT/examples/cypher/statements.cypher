MATCH (s:Statement {userId: 'alice'})
RETURN labels(s) AS labels, s.text AS text, s.conversationId AS conversation
ORDER BY text
