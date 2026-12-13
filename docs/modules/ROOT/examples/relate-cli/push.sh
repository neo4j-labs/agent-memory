relate push --to "$NEO4J_URI" --database ./work.rl \
  --query "MATCH (n)
           WHERE n.syncState = 'local' AND n.space <> 'quarantine:'
             AND (n:Entity OR n:Statement)
           OPTIONAL MATCH (n)-[r]->(m)
           WHERE m.syncState = 'local' AND m.space <> 'quarantine:'
             AND (m:Entity OR m:Statement)
           RETURN n, r, m" \
  --merge-key Entity:id --merge-key Statement:id \
  --rel-key KNOWS:id "$@"
