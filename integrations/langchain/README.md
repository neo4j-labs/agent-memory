# neo4j-agent-memory-langchain

A second framework adapter of neo4j-agent-memory 1.0 (in development): LangChain's chat history, retriever and tools over any object that satisfies `neo4j_agent_memory.api.SyncMemoryAPI`. It is its own distribution, not part of the core's wheel, and it uses nothing of the core beyond `neo4j_agent_memory.api`, `.scope` and `.tools`, so it runs unchanged over the core's `SyncMemory` on embedded Relate or Neo4j, and over any other implementation of the protocol. "Against the protocol only" holds for what the adapter calls on a memory, not for what it imports: the tool specifications, `call_tool_sync` and `render_hit` come from the core's `neo4j_agent_memory.tools`, so the core must be installed even when the memory is another implementation, and the tool texts follow the core's release. Specification: `docs/candidates/phase4-04-langchain-adapter.md`; the protocol is ADR 0109.

**The reference adapter is the Pydantic AI one** (`integrations/pydantic-ai/`, `neo4j-agent-memory-pydantic-ai`; ADR 0128, the owner's decision of 2026-11-28). This adapter stays as a second one. Its chat history is built for `RunnableWithMessageHistory`, which `langchain-core` (1.8.5, seen on 2026-11-27) has deprecated in favour of LangGraph's persistence; it still works there, and a LangGraph checkpointer or store over the protocol is not built.

```python
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory_langchain import MemoryChatMessageHistory, MemoryRetriever, memory_tools

memory = SyncMemory(Memory(RelateStore("./memory.rl")))
memory.setup()

history = MemoryChatMessageHistory(memory, Scope("u1", conversation_id="c1"))
retriever = MemoryRetriever(memory=memory, scope=Scope("u1"))            # or mode="search", k=5
tools = memory_tools(memory, Scope("u1", conversation_id="c1"))           # memory_remember, memory_search, memory_context (+ memory_recall_traces with an embedder)
```

- **`MemoryChatMessageHistory(memory, scope, *, window=None)`**: one conversation. Human, AI and system messages are stored as `user`, `assistant` and `system`; tool messages, and AI messages with no text (only tool calls), are not stored, because they could not be read back as such. A list of content blocks is stored as its text blocks joined by newlines. `clear()` calls `forget` on the conversation: its messages and everything recorded in it (traces, steps, tool calls, statements) go. The owner confirmed this on 2026-11-28 (ADR 0110).
- **`MemoryRetriever(memory=..., scope=..., mode="context" | "search", k=5, token_budget=None)`**: in context mode one document per line of the assembled context, with its section, kind and the ids of the stored items behind it; in search mode one document per hit, its id the hit's id.
- **`memory_tools(memory, scope, *, include=None, read="user", token_budget=None)`**: LangChain `StructuredTool`s built from the core's tool specifications. `include=None` is the default list for this memory (`MEMORY_TOOLS`, less `memory_recall_traces` when its `embedder` is `None`); a list passed, `MEMORY_TOOLS` included, is taken as written. Each returns its result as JSON text; a model's mistake comes back as `{"error": "..."}`. The scope is bound here: no tool argument can name a user, a conversation or a workspace. The four reasoning tools (`memory_start_trace` and the rest) can be included by name; the core's trace decorator (`neo4j_agent_memory.tracing`) records an agent's runs with no model cooperation instead.

The adapter records no traces, holds no state beyond its arguments, and opens and closes nothing: the caller owns the `SyncMemory`.

## Tested with

`langchain-core` 1.8.5, `neo4j-graphrag` 1.24.0, `relate-db` 1.4.0, Python 3.12, on embedded Relate and on Neo4j (2026-11-27). Run from this directory:

```bash
uv sync
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:47687 NAM_TEST_NEO4J_PASSWORD=... NAM_TEST_REQUIRE_NEO4J=1 uv run pytest
```

The Neo4j database the tests point at is wiped, schema included, before each test.

Seen on 2026-11-27: `langchain-core` 1.8.5 marks `RunnableWithMessageHistory`, the usual consumer of a `BaseChatMessageHistory`, as deprecated in favour of LangGraph's persistence. The chat history still works there (the tests use it and pass); a LangGraph checkpointer or store over the protocol is not built.
