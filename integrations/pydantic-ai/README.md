# neo4j-agent-memory-pydantic-ai

The reference framework adapter of neo4j-agent-memory 1.0 (in development; ADR 0128, the owner's decision of 2026-11-28): Pydantic AI history, memory tools, the memory context for each run, and a run's tool calls as a reasoning trace, over any object that satisfies the async `neo4j_agent_memory.api.MemoryAPI`. It is its own distribution, not part of the core's wheel, and it uses nothing of the core beyond `neo4j_agent_memory.api`, `.scope` and `.tools`, so it runs unchanged over the core's `Memory` on embedded Relate or Neo4j, and over any other implementation of the protocol. It depends on `pydantic-ai-slim` (the framework without model providers' SDKs); install the provider extra you use, such as `pydantic-ai-slim[openai]`. Specification: `docs/candidates/phase4-06-pydantic-ai-adapter.md`.

```python
from pydantic_ai import Agent
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history

memory = Memory(RelateStore("./memory.rl"))
await memory.setup()
scope = Scope("u1", conversation_id="c1")

agent = Agent("openai:gpt-5.1", capabilities=[MemoryCapability(memory, scope)])
result = await agent.run("What is my budget?", message_history=await load_history(memory, scope))
```

- **`MemoryCapability(memory, scope, *, tools=None, read="user", token_budget=None, context=True, store=True, trace=True, strict=False, authority="user")`**: a Pydantic AI capability. `scope` is a `Scope` or a function of the run's dependencies returning one (`lambda deps: deps.scope`); a model never chooses it. With `context`, the model is given `memory.context()` for the run's prompt, read once per run and never stored, at the framework's capability authority `authority` (below). With `tools`, the named memory tools (with `None`, the default: `memory_remember`, `memory_search`, `memory_context`, and `memory_recall_traces` unless the memory's `embedder` is `None`; a list passed, `MEMORY_TOOLS` included, is taken as written; the four trace tools by name; `()` for none) are offered. With `store`, the run's new messages are stored through `remember` when it ends. With `trace`, each function-tool execution of the run (not output tools) is recorded, and the run is written as one reasoning trace through the protocol's four trace calls: one step per tool call in call order, the output as outcome, success not recorded, or `success=False` and the exception when the run raised. After a run, a failure to store or trace is logged at `WARNING` on `neo4j_agent_memory_pydantic_ai` and the run's result kept; `strict=True` raises instead.
- **`load_history(memory, scope, *, limit=None)`**: the conversation as Pydantic AI messages, for `message_history=`. User, system and tool messages become `ModelRequest` parts; assistant messages become `ModelResponse`s with their text and tool calls. Notes stored by `memory_remember` are not turns of the dialogue and are left out.
- **`save_messages(memory, scope, messages)`**: what the capability does after a run, for a caller who stores by hand. Nothing is stored twice: a run's messages land on ids derived from the run, and messages `load_history` returned are skipped.
- **`memory_toolset(memory, scope, *, include=None, read="user", token_budget=None)`**: the memory tools alone, as a `FunctionToolset`.

What is stored: a system prompt as role `system` (which the core reads as trusted text), a user prompt's text as `user`, a reply's text with its tool calls (in metadata) as `assistant`, a tool's return as `tool` with its name, call id and outcome (in metadata). Not stored: images, files, thinking, provider-side tool calls, the run's instructions, and the memory context at any authority. Restoring tool calls needs the stored messages' `metadata`, which a protocol caller reads as optional (ADR 0129, accepted on 2026-11-28); over an implementation without it, the history is text only. Storing the system prompt and recording every run, tool calls or not, are the owner's choices of 2026-11-28 (ADR 0128, dated note). **Authority.** By default (`authority="user"`, the owner's decision of 2026-11-28, ADR 0128) the memory context reaches the model at the framework's `user` authority: not as instructions, but in the user's turn, framed by the framework as attached by the application on the user's behalf. Remembered text is what users said earlier, not what the application tells the model to do, so it is framed as data: a sentence someone once typed into the conversation does not become an instruction in the application's voice. A caller who wants the memory text as instructions raises it with `MemoryCapability(..., authority="operator")`. `authority` is the framework's own capability attribute (`AbstractCapability.authority`), declared here as a field; the framework's `with_authority()` can only lower it, so `with_authority("none")` still works to frame it as third-party data, but `with_authority("operator")` on the default does not raise it. The authority covers the context only: the memory tools' names, descriptions and return values reach the model as the framework sends any tool's, which it does not cap.

Not done (the specification, section 8, has the list): Pydantic AI's `ConversationStore` interface, loading history without `message_history=`, `run_sync` over Neo4j, durable execution.

## Tested with

`pydantic-ai-slim` 2.77.0, `neo4j-graphrag` 1.24.0, `relate-db` 1.4.0, Python 3.12, on embedded Relate and on Neo4j (2026-11-28), with the framework's `TestModel` and `FunctionModel` only.

**One release of the framework only.** The adapter has been tested against `pydantic-ai-slim` 2.77.0 and no other release, earlier or later. The capability hooks it uses (`for_run`, `get_instructions`, `get_toolset`, `wrap_tool_execute`, `wrap_run`) and the capability authority it sets were read in that release's source. So the dependency's lower bound is that release (`pydantic-ai-slim>=2.77,<3`); whether earlier 2.x releases would work was not checked, and a later 2.x release that changes these hooks would show first in this suite.

Run from this directory:

```bash
uv sync
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:47687 NAM_TEST_NEO4J_PASSWORD=... NAM_TEST_REQUIRE_NEO4J=1 uv run pytest
```

The Neo4j database the tests point at is wiped, schema included, before each test.
