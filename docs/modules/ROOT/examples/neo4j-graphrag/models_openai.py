"""The LLM from OpenAI: gpt-4.1-mini. Save this file as models.py.

Needs the OpenAI client (`pip install "neo4j-graphrag[openai]"`) and OPENAI_API_KEY in the environment.
"""

from neo4j_graphrag.llm import OpenAILLM

llm = OpenAILLM(model_name="gpt-4.1-mini", model_params={"temperature": 0})
