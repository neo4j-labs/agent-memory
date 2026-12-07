MATCH (e:Entity)
WHERE e.name IN ['Alice', 'Bob']
RETURN e.userId AS user, e.name AS name, e.description AS description
ORDER BY user, name
