relate pull --database ./work.rl \
  --query "MATCH (n:Entity {space:'user:alice'})
           OPTIONAL MATCH (n)-[r:KNOWS|RELATED_TO]->(m:Entity {space:'user:alice'})
           RETURN n, r, m"
