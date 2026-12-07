MATCH (source:Entity {userId: 'alice'})-[r]->(target:Entity)
RETURN source.name AS source, type(r) AS type, r.predicate AS predicate, target.name AS target
ORDER BY type, source, target
