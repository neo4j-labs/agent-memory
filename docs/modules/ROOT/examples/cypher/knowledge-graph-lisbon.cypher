MATCH path = (:Entity {userId: 'alice', name: 'Lisbon'})-[*1..2]-(other:Entity)
RETURN path
ORDER BY length(path), other.name
