MATCH path = (d:Decision {userId: 'alice'})-[:ABOUT]->(:Entity)-[:LOCATED_IN*1..2]->(:Entity)
RETURN path
ORDER BY length(path)
