MATCH (s:Statement {userId: 'alice'})
WHERE s:Fact OR s:Preference
RETURN CASE WHEN s:Fact THEN 'fact' ELSE 'preference' END AS kind, s.text AS text, s.conversationId AS conversation
ORDER BY kind, text
