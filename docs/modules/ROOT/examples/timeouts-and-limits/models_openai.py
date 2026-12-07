"""The models, with a timeout and a retry count on each client. Save this file as models.py.

Needs the OpenAI client (`pip install "neo4j-graphrag[openai]"`) and OPENAI_API_KEY in the environment.
"""

from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig

EMBEDDING = EmbeddingConfig(model="text-embedding-3-small", dimensions=1536)
# timeout (seconds) and max_retries are passed on to the OpenAI client.
embedder = OpenAIEmbeddings(model="text-embedding-3-small", timeout=20, max_retries=2)
llm = OpenAILLM(
    model_name="gpt-4.1-mini",
    model_params={"temperature": 0, "max_completion_tokens": 4000},
    timeout=120,
    max_retries=2,
)
