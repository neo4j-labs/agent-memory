"""The embedding model: OpenAI's text-embedding-3-small. Save this file as models.py.

Needs the OpenAI client (`pip install openai`) and OPENAI_API_KEY in the environment.
"""

from neo4j_graphrag.embeddings import OpenAIEmbeddings

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="text-embedding-3-small", dimensions=1536)
embedder = OpenAIEmbeddings(model="text-embedding-3-small")
