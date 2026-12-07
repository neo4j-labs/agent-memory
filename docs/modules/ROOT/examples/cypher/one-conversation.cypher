MATCH (c:Conversation {userId: 'alice', id: 'trip-planning'})-[:HAS_MESSAGE]->(m:Message)
RETURN m.index AS turn, m.role AS role, m.content AS content
ORDER BY turn
