"""The agent's model run locally by Ollama: llama3.2. Save this file as models.py.

Needs Pydantic AI's OpenAI client, which it uses for Ollama's OpenAI-compatible endpoint
(`pip install "pydantic-ai-slim[openai]"`), Ollama running on this machine with the model
pulled (`ollama pull llama3.2`), and OLLAMA_BASE_URL=http://localhost:11434/v1 in the
environment.
"""

model = "ollama:llama3.2"
