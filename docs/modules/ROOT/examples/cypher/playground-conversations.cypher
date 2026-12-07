MATCH (c:Conversation)-[r:HAS_MESSAGE]->(m:Message)
RETURN c, r, m
