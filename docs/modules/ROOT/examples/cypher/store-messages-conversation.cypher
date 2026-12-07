MATCH (c:Conversation {id: 'restaurants', userId: 'alice'})-[:HAS_MESSAGE]->(m:Message)
RETURN m.index AS index, m.role AS role, m.createdAt AS createdAt, m.content AS content
ORDER BY m.createdAt, m.index
