MATCH (s:Statement {userId: 'alice'})
RETURN labels(s) AS labels, s.text AS text, s.conversationId AS conversation,
       EXISTS { (s)-[:EXTRACTED_FROM]->(:Message) } AS drawnFromMessage
ORDER BY text
