"""Save as models.py. Install neo4j-graphrag[openai], start Ollama and run ollama pull llama3.1.

Use Ollama's OpenAI-compatible endpoint for structured output.
"""

from neo4j_graphrag.llm import OpenAILLM

llm = OpenAILLM(
    model_name="llama3.1",
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # The client requires a key. Ollama ignores it.
    model_params={"temperature": 0, "max_tokens": 4000},
)
