docker run --detach \
  --name nam-neo4j \
  --publish 7474:7474 --publish 7687:7687 \
  --env NEO4J_AUTH=neo4j/change-this-password \
  --volume "$PWD/neo4j-data:/data" \
  neo4j:2026.10.2-community
