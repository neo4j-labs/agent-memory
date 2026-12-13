"""Save as models.py. Install neo4j-graphrag[openai] and set OPENAI_API_KEY."""

from neo4j_graphrag.llm import OpenAILLM

llm = OpenAILLM(
    model_name="gpt-4.1-mini",
    model_params={"temperature": 0, "max_completion_tokens": 4000},
)
