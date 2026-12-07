MATCH (a:Entity {userId: 'alice'})-[r]->(b:Entity)
RETURN a, r, b
