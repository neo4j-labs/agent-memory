"""Stand-ins for the chat-agent tutorial (docs/modules/ROOT/examples/chat-agent/).

The default stand-ins, and one reply more: the chat agent calls its LLM with no output
model (`response_format` is None, so the call's name is "text"), and the scripted LLM
answers every such call with the same short line. A real model answers the user, using
the memory in its prompt; the page says that the output shown comes from these stand-ins.
"""

from docs_models import ScriptedEmbedder, ScriptedLLM, scripted_embedding

EMBEDDING = scripted_embedding()
embedder = ScriptedEmbedder()
llm = ScriptedLLM({"text": lambda input: "(scripted reply)"})
