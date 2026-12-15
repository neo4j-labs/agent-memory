## Highlights

- Turn stored Bolt conversations into source-linked facts, preferences, instructions and decisions with opt-in session distillation.
- Build token-budgeted hybrid context from conversations, distilled memory, entity relationships and optional conversation threads.
- Preserve messages when embedding fails and backfill missing entity vectors after bulk imports.
- Retrieve recent conversation history correctly and keep message searches within the requested session.
- Use OpenAI reasoning models and track request and token usage by model.

## Breaking changes

- `MemoryClient` rejects directly supplied ontologies with reserved node labels such as `Fact`, `Preference` and `Tool`, raising `ValueError` during construction.

## Migration

- Call `document.reserved_labels()` on your `OntologyDocument` instance and rename conflicting ontology labels before constructing `MemoryClient`. Check the built-in `scientific` template's `tool` label in particular.

## Install

```sh
pip install neo4j-agent-memory==0.9.0
```

[PyPI](https://pypi.org/project/neo4j-agent-memory/0.9.0/) · [Full changelog](https://github.com/neo4j-labs/agent-memory/blob/python-v0.9.0/CHANGELOG.md)

<details>
<summary>Python pull requests and contributors</summary>

[#112](https://github.com/neo4j-labs/agent-memory/pull/112), [#154](https://github.com/neo4j-labs/agent-memory/pull/154), [#166](https://github.com/neo4j-labs/agent-memory/pull/166), [#171](https://github.com/neo4j-labs/agent-memory/pull/171), [#175](https://github.com/neo4j-labs/agent-memory/pull/175), [#378](https://github.com/neo4j-labs/agent-memory/pull/378), [#389](https://github.com/neo4j-labs/agent-memory/pull/389), [#395](https://github.com/neo4j-labs/agent-memory/pull/395), [#397](https://github.com/neo4j-labs/agent-memory/pull/397), [#398](https://github.com/neo4j-labs/agent-memory/pull/398), [#399](https://github.com/neo4j-labs/agent-memory/pull/399), [#450](https://github.com/neo4j-labs/agent-memory/pull/450), [#567](https://github.com/neo4j-labs/agent-memory/pull/567), [#585](https://github.com/neo4j-labs/agent-memory/pull/585), [#586](https://github.com/neo4j-labs/agent-memory/pull/586), [#587](https://github.com/neo4j-labs/agent-memory/pull/587)

Thanks to AhmedHamadto, JennyMa11, Lucien-rose, Navaneethp007, danieltsai0423, johnymontana, steveonjava.

</details>
