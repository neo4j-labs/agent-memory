WITH 'alice' AS user
MATCH (a:Entity)-[pair:SAME_AS]->(b:Entity)
WHERE pair.status = 'pending'
  AND a.userId = user AND b.userId = user
  AND a.space = 'user:' + user AND b.space = a.space
  AND a.mergedInto IS NULL AND b.mergedInto IS NULL
RETURN a.id AS source_id, a.name AS source, b.id AS target_id, b.name AS target,
       pair.confidence AS similarity, pair.evidence AS evidence
ORDER BY source_id, target_id
