"""A local model run by Ollama: llama3.2. Save this file as models.py.

Needs the OpenAI client (`pip install "neo4j-graphrag[openai]"`), Ollama running on this
machine, and the model pulled (`ollama pull llama3.2`).

The LLM is reached through Ollama's OpenAI-compatible endpoint with neo4j-graphrag's
OpenAILLM, which supports structured output; the knowledge-graph extractor below asks for it.
"""

from neo4j_graphrag.llm import OpenAILLM

llm = OpenAILLM(
    model_name="llama3.2",
    model_params={"temperature": 0},
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama ignores the key, but the OpenAI client needs one
)
