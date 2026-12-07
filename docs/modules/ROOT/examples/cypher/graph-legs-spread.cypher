// The walk of the spread leg for a question naming Casa do Rio and Lisbon:
// the two entities, their neighbours over typed relations, then the statements about any of them.
MATCH (seed:Entity {userId: 'alice'})
WHERE seed.name IN ['Casa do Rio', 'Lisbon']
OPTIONAL MATCH (seed)-[:LOCATED_IN|KNOWS|SUBSIDIARY_OF|RELATED_TO]-(neighbour:Entity {userId: 'alice'})
WITH collect(DISTINCT seed) + collect(DISTINCT neighbour) AS reached
UNWIND reached AS entity
WITH DISTINCT entity
OPTIONAL MATCH (statement:Statement)-[:ABOUT]->(entity)
RETURN DISTINCT entity.name AS entity, statement.text AS statement
ORDER BY entity, statement
