MATCH (p:PipelineMeta {id: 'schema'})
RETURN p.schemaVersion AS schemaVersion, p.schemaDraft AS schemaDraft, p.embeddingDimensions AS embeddingDimensions,
       p.embeddingModel AS embeddingModel
