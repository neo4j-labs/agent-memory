"""The models, run locally by Ollama, with a timeout on each client. Save this file as models.py.

Needs the Ollama and OpenAI clients (`pip install "neo4j-graphrag[ollama,openai]"`), Ollama running,
and both models pulled (`ollama pull nomic-embed-text`, `ollama pull llama3.1`). The LLM is reached
through Ollama's OpenAI-compatible endpoint with OpenAILLM, because neo4j-graphrag's OllamaLLM does
not support structured output, which the write stages need.
"""

from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="nomic-embed-text", dimensions=768)
# timeout (seconds) is passed on to the Ollama client.
embedder = OllamaEmbeddings(model="nomic-embed-text", timeout=20)
llm = OpenAILLM(
    model_name="llama3.1",
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama ignores it; the OpenAI client needs one
    model_params={"temperature": 0, "max_tokens": 4000},
    timeout=300,  # passed on to the OpenAI client
    max_retries=1,
)
