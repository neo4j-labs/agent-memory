"""The station names and budget changes in the GDS write guide."""

from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding

EMBEDDING = scripted_embedding()
embedder = ScriptedEmbedder()
llm = ScriptedLLM(
    entities={f"Lisbon Oriente {suffix}": ("location", None) for suffix in ("Station", "Stn", "Stop")},
    slots=[(r"train budget is (?:now )?(\d+ euros)", "Alice", "monthly train budget")],
)
