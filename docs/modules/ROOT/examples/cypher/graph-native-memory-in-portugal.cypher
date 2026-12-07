MATCH (place:Entity {userId: 'alice', name: 'Portugal'})<-[:LOCATED_IN|SUBSIDIARY_OF*1..2]-(x:Entity)
RETURN DISTINCT x.name AS name, x.type AS type
ORDER BY name
