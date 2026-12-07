MATCH (p:PipelineMeta)
RETURN p.id AS id, p.schemaVersion AS schemaVersion, p.embeddingDimensions AS embeddingDimensions
ORDER BY id
