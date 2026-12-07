"""The default stand-ins: what a model-backed example's `models.py` holds in the tests
unless its group names another module (`stand_in = "..."` in `group.toml`).

The names follow the provider files' convention (docs/README.md): `EMBEDDING`, the
`EmbeddingConfig` naming the embedding model and its dimensions; `embedder`; `llm`.
"""

from docs_models import ScriptedEmbedder, ScriptedLLM, scripted_embedding

EMBEDDING = scripted_embedding()
embedder = ScriptedEmbedder()
llm = ScriptedLLM()
