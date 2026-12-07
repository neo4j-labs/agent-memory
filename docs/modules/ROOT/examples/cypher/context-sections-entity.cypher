// What the Entities section reads for one entity the question names:
// the entity, its relations to the user's other entities, and the statements about it.
MATCH (e:Entity {userId: 'alice', name: 'Casa do Rio'})
OPTIONAL MATCH (e)-[r]-(other:Entity {userId: 'alice'})
OPTIONAL MATCH (s:Statement)-[:ABOUT]->(e)
RETURN e.name AS entity, e.type AS type, e.description AS description,
       collect(DISTINCT type(r) + ' ' + other.name) AS relations,
       collect(DISTINCT s.text) AS statements
