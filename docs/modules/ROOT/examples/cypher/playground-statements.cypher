MATCH (s:Statement)
OPTIONAL MATCH (s)-[r]->(e:Entity)
RETURN s, r, e
