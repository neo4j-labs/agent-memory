"""Save as models.py. Install neo4j-graphrag[openai] and set OPENAI_API_KEY."""

from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="text-embedding-3-small", dimensions=1536)
embedder = OpenAIEmbeddings(model=EMBEDDING.model)
llm = OpenAILLM(model_name="gpt-4.1-mini", model_params={"temperature": 0})
