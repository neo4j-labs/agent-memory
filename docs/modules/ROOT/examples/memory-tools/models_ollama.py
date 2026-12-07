"""Local models run by Ollama: llama3.2, which can call tools, and nomic-embed-text. Save this
file as models.py.

Needs the Ollama client (`pip install "neo4j-graphrag[ollama]"`), Ollama running on this
machine, and the models pulled (`ollama pull llama3.2` and `ollama pull nomic-embed-text`).
"""

from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.llm import OllamaLLM

from neo4j_agent_memory import EmbeddingConfig

llm = OllamaLLM(model_name="llama3.2")
EMBEDDING = EmbeddingConfig(model="nomic-embed-text", dimensions=768)
embedder = OllamaEmbeddings(model="nomic-embed-text")
