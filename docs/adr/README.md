# Architecture decision records

This Relate Markdown vault records design decisions for the Python 1.0 rewrite. [DESIGN.md](../../DESIGN.md) describes the architecture through Workbench core. Source and tests establish current behavior.

## Find a decision

- [Core, storage, scope and schema](ADR/0002.md) · [Deterministic ingest](ADR/0003.md) · [Schema drafts](ADR/0241.md)
- [Scoped flush](ADR/0231.md) · [Flush ceilings](ADR/0234.md) · [Whole-partition erasure](ADR/0236.md)
- [Caller IDs and replay](ADR/0239.md) · [Search leg reports](ADR/0228.md) · [Trace retrieval](ADR/0339.md)
- [Antora site](ADR/0163.md) · [Executable examples](ADR/0169.md) · [Generated reference](ADR/0170.md)
- [Principal sessions](ADR/0285.md) · [Permissions](ADR/0287.md) · [Public identifiers](ADR/0288.md) · [Concurrent revisions](ADR/0300.md)
- [Milestone sequence](ADR/0222.md) · [Workbench](ADR/0284.md) · [Curation](ADR/0177.md) · [Local sync](ADR/0183.md)

Browse all [numbered notes](ADR/) or query the vault from the repository root with Relate 1.6 or later. Opening it read-only works on a fresh checkout and leaves the Markdown untouched.

```bash
relate query --database docs/adr --snapshot-format markdown --read-only \
  --param 'id="0236"' 'MATCH (a:ADR {name: $id}) RETURN a.title, a.status, a.body'

relate query --database docs/adr --snapshot-format markdown --read-only \
  'MATCH (a:ADR)-[r]->(b:ADR {name: "0236"}) RETURN a.name, a.title, type(r) ORDER BY a.name LIMIT 20'

relate query --database docs/adr --snapshot-format markdown --read-only \
  'MATCH (a:ADR {availability: "planned"}) RETURN a.name, a.title ORDER BY a.name LIMIT 30'
```

`status` records the decision (`proposed`, `accepted`, `superseded`, or `rejected`). `availability` records what a reader should expect (`implemented`, `planned`, or `historical`). An accepted decision may still be planned.

Agents and other contributors who are not maintainers write new ADRs with `status: proposed`. Only a maintainer can accept or reject an ADR. See the [maintainer rulings](https://github.com/neo4j-labs/agent-memory/issues/507#issuecomment-7758928070).

You can discuss and implement a proposal unless the issue requires a ruling first. Changes to public contracts, isolation, erasure, the schema or dependencies require explicit maintainer acceptance of the ADR before merge. The ADR and implementation can share a PR. If the issue requires a ruling before building, wait for a written maintainer answer on the issue and quote it in the PR.

## Add or revise a decision

1. Check related notes and the current source. An accepted decision changes a lasting contract or design. Routine code changes belong in their PR.
2. Add one note at `ADR/NNNN.md` with the next unused four-digit ID. IDs through 0335 belong to the predecessor decision catalog. Historical gaps are reserved. Add new decisions after the highest ID already in this vault. Agents and other contributors who are not maintainers write new ADRs with `status: proposed`. Only a maintainer can accept or reject an ADR.
3. Give it a short title and area. As appropriate, cover context, decision, alternatives, consequences, and links to source, tests or a public issue or PR. Record what the evidence supports. Backfilled notes are public summaries with their original IDs. The vault covers the core and related public project decisions. It leaves benchmark operations and private development history in their own records.
4. Add relevant links under `REFINES`, `SUPERSEDES`, or `DEPENDS_ON` using `[[ADR/NNNN]]` and make sure the target exists. GitHub readers can also follow ordinary Markdown links to the related notes.
5. A maintainer records acceptance or rejection in their own commit or an explicit PR review. Contributors may apply that written instruction in the same PR if they quote and link the decision in the ADR’s evidence. [#508](https://github.com/neo4j-labs/agent-memory/issues/508) covers the fields for the decision date and who decided.
6. For a replacement, add a new note with a `SUPERSEDES` link. Keep the earlier decision in force until a maintainer accepts its replacement. Only then mark the earlier ADR `superseded`. For a partial replacement, name the rule that changed and preserve the rest. Keep the earlier note’s ID and historical body. Use `REFINES` when the new note clarifies an existing rule without replacing it.

Frontmatter follows the schema in [ontology.yaml](ontology.yaml).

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

Edit Markdown when the vault is closed. Use read-only Relate for checks and avoid committing its generated indexes, log, locks or database state. See the [Relate vault documentation](https://relatedb.ai/docs/guides/storage/obsidian-vault/) for how frontmatter links become relationships.
