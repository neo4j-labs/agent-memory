MATCH (d:Decision {userId: 'alice'})-[:ABOUT]->(e:Entity)
OPTIONAL MATCH (t:ReasoningTrace {id: d.traceId})
RETURN d.chosen AS chosen, d.alternatives AS over, d.reason AS reason, e.name AS about, t.task AS task
