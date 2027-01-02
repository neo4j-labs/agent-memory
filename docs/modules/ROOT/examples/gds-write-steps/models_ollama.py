"""Save as models.py. Install neo4j-graphrag[ollama,openai] and start Ollama.
Run ollama pull nomic-embed-text and ollama pull llama3.1.
"""

from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="nomic-embed-text", dimensions=768)
embedder = OllamaEmbeddings(model=EMBEDDING.model)
llm = OpenAILLM(
    model_name="llama3.1",
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # The OpenAI client requires a key. Ollama ignores it.
    model_params={"temperature": 0},
)
