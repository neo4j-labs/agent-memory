# Architecture decision records

This Relate Markdown vault records design decisions for the Python 1.0 rewrite. [DESIGN.md](../../DESIGN.md) describes the architecture of this branch, including workbench memory, curation and local sync. Source and tests establish current behavior.

## Find a decision

- [Core, storage, scope and schema](ADR/0002.md) · [Deterministic ingest](ADR/0003.md) · [Schema drafts](ADR/0241.md)
- [Scoped flush](ADR/0231.md) · [Flush ceilings](ADR/0234.md) · [Whole-partition erasure](ADR/0236.md)
- [Caller IDs and replay](ADR/0239.md) · [Search leg reports](ADR/0228.md) · [Trace retrieval](ADR/0339.md)
- [Antora site](ADR/0163.md) · [Executable examples](ADR/0169.md) · [Generated reference](ADR/0170.md)
- [Principal sessions](ADR/0285.md) · [Permissions](ADR/0287.md) · [Public identifiers](ADR/0288.md) · [Concurrent revisions](ADR/0300.md)
- [Milestone sequence](ADR/0222.md) · [Workbench](ADR/0284.md) · [Curation](ADR/0177.md) · [Local sync](ADR/0183.md)

Browse all [numbered notes](ADR/) or query the vault from the repository root with Relate 1.6 or later. Open it read-only on a fresh checkout. The four queries show ADR 0236, its incoming links, planned work and decisions missing a reason. The last query should return no rows.

```bash
relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl \
  --param 'id="0236"' 'MATCH (a:ADR {name: $id}) RETURN a.title, a.status, a.body'

relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl \
  'MATCH (a:ADR)-[r]->(b:ADR {name: "0236"}) RETURN a.name, a.title, type(r) ORDER BY a.name LIMIT 20'

relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl \
  'MATCH (a:ADR {availability: "planned"}) RETURN a.name, a.title ORDER BY a.name LIMIT 30'

relate query --database docs/adr --snapshot-format markdown --read-only --mode jsonl --max-rows 0 \
  'MATCH (a:ADR) WHERE a.status <> "proposed" AND NOT (a.body =~ "(?ms).*^## Reason[ \\t]*\\n\\s*[^#\\s].*") RETURN a.name, a.title ORDER BY a.name'
```

`status` records the decision (`proposed`, `accepted`, `superseded`, or `rejected`). `availability` records what a reader should expect (`implemented`, `planned`, or `historical`). An accepted decision may still be planned.

Agents and other contributors who are not maintainers write new ADRs with `status: proposed`. Only a maintainer can accept or reject an ADR. See the [maintainer rulings](https://github.com/neo4j-labs/agent-memory/issues/507#issuecomment-7758928070).

You can discuss and implement a proposal unless the issue requires a ruling first. Changes to public contracts, isolation, erasure, the schema or dependencies require explicit maintainer acceptance of the ADR before merge. The ADR and implementation can share a PR. If the issue requires a ruling before building, wait for a written maintainer answer on the issue and quote it in the PR.

## Add or revise a decision

1. Check related notes and the current source. An accepted decision changes a lasting contract or design. Routine code changes belong in their PR.
2. Until Part 2 of [#508](https://github.com/neo4j-labs/agent-memory/issues/508) merges, ask on that issue for a free four-digit ID. The [maintainer reserved 0365–0438](https://github.com/neo4j-labs/agent-memory/issues/508#issuecomment-7758928945) for those notes. The predecessor catalog owns IDs through 0335. Backfills keep their original IDs and all historical gaps stay reserved. Never claim an apparent gap. Use the assigned ID for both `ADR/NNNN.md` and `name`.
3. Give it a short title and area. As appropriate, cover context, decision, alternatives, consequences, and links to source, tests or a public issue or PR. Record what the evidence supports. Backfilled notes are public summaries with their original IDs. The vault covers the core and related public project decisions. It leaves benchmark operations and private development history in their own records.
4. Add relevant links under `REFINES`, `SUPERSEDES`, or `DEPENDS_ON` using `[[ADR/NNNN]]` and make sure the target exists. Use `DEPENDS_ON` for a prerequisite. For GitHub readers, add relative Markdown links such as `[ADR 0002](0002.md)` in the new note.
5. A maintainer records acceptance or rejection in their own commit or an explicit PR review. Contributors may apply that written instruction in the same PR if they quote and link the decision in the ADR’s evidence. Record the date, who decided and the reason as shown below.
6. For a replacement, add a new note with a `SUPERSEDES` link. Keep the earlier decision in force until a maintainer accepts its replacement. Only then change the earlier ADR’s status line to `superseded`. Preserve its original decision date and decider. For a partial replacement, name the rule that changed and preserve the rest. Keep the earlier note’s ID and historical body. Use `REFINES` when the new note clarifies an existing rule without replacing it.

### Proposals

Follow the [frontmatter schema](ontology.yaml). A proposal omits both `decided` and `decided_by`.

```yaml
---
type: ADR
name: "NNNN"
title: "A concise decision title"
status: proposed
area: storage
availability: planned
REFINES:
  - "[[ADR/0002]]"
---
```

### Decisions

An accepted, rejected or superseded note records the original decision. Use a quoted calendar date in `YYYY-MM-DD` format for `decided`, or `"not recorded"` if the date is unknown. Set `decided_by` to `maintainer` or `not recorded`. In `## Reason`, give the supplied reason. If none was recorded, write exactly `No reason recorded.` Leave context, alternatives and consequences optional.

For ADRs 0001–0335, the [maintainer declined to supply a historical list](https://github.com/neo4j-labs/agent-memory/issues/509#issuecomment-7758930067) and instructed contributors to “Use `not recorded` for missing decision dates and deciders.”

```markdown
---
type: ADR
name: "NNNN"
title: "A concise decision title"
status: accepted
decided: "2026-12-13"
decided_by: maintainer
area: storage
availability: planned
REFINES:
  - "[[ADR/0002]]"
---

## Decision

State the rule the maintainer accepted.

## Reason

No reason recorded.
```

### Check the vault

Run `uv run --locked --extra relate pytest -q tests/test_adr_vault.py tests/test_adr_queries.py` for the Markdown and query checks. With the Relate CLI on your path, run `uv run --locked --extra relate python .github/scripts/check_adr_queries.py` from the repository root to check the four queries above.

Edit Markdown when the vault is closed. Use read-only Relate for checks and avoid committing its generated indexes, log, locks or database state. See the [Relate vault documentation](https://relatedb.ai/docs/guides/storage/obsidian-vault/) for how frontmatter links become relationships.
