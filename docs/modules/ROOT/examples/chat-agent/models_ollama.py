"""Local models run by Ollama: nomic-embed-text and llama3.2. Save this file as models.py.

Needs the Ollama and OpenAI clients (`pip install "neo4j-graphrag[openai,ollama]"`),
Ollama running on this machine, and both models pulled (`ollama pull nomic-embed-text`,
`ollama pull llama3.2`).

The LLM is reached through Ollama's OpenAI-compatible endpoint with neo4j-graphrag's
OpenAILLM: neo4j-graphrag's own OllamaLLM does not report structured output, which the
memory's write stages need.
"""

from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="nomic-embed-text", dimensions=768)
embedder = OllamaEmbeddings(model="nomic-embed-text")
llm = OpenAILLM(
    model_name="llama3.2",
    model_params={"temperature": 0, "max_tokens": 4000},
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama ignores the key, but the OpenAI client needs one
)
