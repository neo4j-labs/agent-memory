"""The embedding model: nomic-embed-text, run locally by Ollama. Save this file as models.py.

Needs the Ollama client (`pip install ollama`), Ollama running, and the model pulled
(`ollama pull nomic-embed-text`).
"""

from neo4j_graphrag.embeddings import OllamaEmbeddings

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="nomic-embed-text", dimensions=768)
embedder = OllamaEmbeddings(model="nomic-embed-text")
