from neo4j_agent_memory import ConfigError, EmbeddingConfig, MemoryConfig

# tag::build[]
config = MemoryConfig(embedding=EmbeddingConfig(model="text-embedding-3-small", dimensions=1536))
config = config.with_values({"context.token_budget": 2000, "search.fulltext_overfetch": 20})
# end::build[]

# tag::read[]
print(config.context.token_budget)
print(config.to_dict()["search.fulltext_overfetch"])
# end::read[]

# tag::invalid[]
for change in ({"context.fusion": "average"}, {"context.no_such_value": 1}):
    try:
        config.with_values(change)
    except ConfigError as error:
        print(error)
# end::invalid[]
