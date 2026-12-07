MATCH (d:Decision)-[:ABOUT]->(e:Entity)
MATCH (t:ReasoningTrace {id: d.traceId})
RETURN d.userId AS user, d.chosen AS chosen, d.alternatives AS over, d.reason AS reason,
       e.name AS about, t.task AS task, t.success AS traceSucceeded
ORDER BY user
