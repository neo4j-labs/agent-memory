"""The models from OpenAI: gpt-4.1-mini, which can call tools, and text-embedding-3-small.
Save this file as models.py.

Needs the OpenAI client (`pip install "neo4j-graphrag[openai]"`) and OPENAI_API_KEY in the environment.
"""

from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

llm = OpenAILLM(model_name="gpt-4.1-mini", model_params={"temperature": 0})
EMBEDDING = EmbeddingConfig(model="text-embedding-3-small", dimensions=1536)
embedder = OpenAIEmbeddings(model="text-embedding-3-small")
