# Refresh the three Agent Memory notebooks

## Destination

Readers can run notebooks 01–03 from [PR #554][pr] against the current 1.0 APIs and see the seven fixes from [PR #569][fixes] in the cells, explanations and saved results.

## Starting point and scope

The reviewed [notebook revision][examples] contains all three stories. The [1.0 revision][base] contains the fixes. The design branch starts from the [merge preview][preview] of these two revisions. Compare the notebook work against that preview to isolate the refresh.

Preserve the support tickets, the Neo4j graph comparison and the three agents working offline. Limit related edits to their helpers, the examples guide and the pages that describe how the notebooks use Neo4j. Leave notebook 00, the library, schema, CI runner and unrelated how-tos alone.

## Notebook 01 · One agent on Relate

- **Skills ([#501][skills]).** Keep `learn(dana)` for personal memory. A family needs a successful trace. Turn on `context.skills` explicitly because agents are off. Ask the diagnostic question through `context()` and show a procedure in the Skills section. The renderer marks omitted steps. Remove the separate procedure lookup and the claim that it silently truncates.
- **Optional workbench.** Request a draft with `skills.distill`, run `bench.flush(support_agent)`, and show the skills stage and completed job. Use the same agent and question before and after the reviewer publishes. Check the draft ID is absent from context sources before publication and present in Skills afterwards. The default follows `agents.enabled`. Keep the decorator and workbench sections independently skippable.
- **Budget ([#502][budget]).** Keep guidance on and drop the forced composition switch. Compare 3,000, 800, 300 and 120 tokens. The budget must cover each line and any added guidance together. Check the total at each budget. In this story, a failed trace must never displace a higher-ranked success that did not fit. Use trace source IDs to show the order. When no trace fits, the section can be absent.
- **Reopening and review ([#505][reset]).** Keep one temporary directory per run for isolation. Use named files for the story and workbench, close before reopening, and remove the nested random workbench directory. On a rerun, reset an initialized example file before reseeding it. A live Relate writer still locks its file. Show Dana's pending entity pairs with `review.pending(dana)`, including the empty case.

## Notebook 02 · Neo4j and Graph Data Science

Keep the caller-owned driver and remove its notification override ([#504][driver]). The store sets its own session defaults. Close both memories and then the driver. Use the same personal Skills and guidance settings as 01. Keep the same graph question and 1,500 tokens on both sides of the GDS comparison, the graph widget and saved SVG, and the Browser queries. Show the key-rotation procedure through context after GDS learning. Give each dedicated skill query enough room for the procedure within the default 20% share.

Use `review.pending(dana)` to find the Tom and Thomas Becker pair. If pending, confirm that specific pair with `review.decide` using the story's evidence. Otherwise report what resolution found. Other pairs stay untouched. Retain the graph view of the reconciliation lane because the stage report does not expose it.

## Notebook 03 · Organisational memory

- **Refresh ([#483][refresh]).** The library validates the slice and installs it in bounded transactions. Explain retrying an interrupted pull while ordinary access is suspended. Keep the small example readable and the final three-item budget for salience ranking. Large vectors and interrupted refreshes have dedicated library tests.
- **HTTP ([#545][http]).** This issue is open. The reviewed revision ships `neo4j_agent_memory.nams.NamsRemote` under the `nams` extra. Keep it and the in-process reference server. Remove speculation about future imports. Preserve the offline interval, denied writes, grant change and retry.
- **Curation ([#495][curation]).** Keep the unique Blender B9 entity. Identify exactly one lid-seal proposal with two distinct supporting facts from support and research. Show the supporting agents and reasons for human review. Explicit facts alone supply no trusted message evidence. Avoid fixed totals for unrelated proposals. Keep the team → workspace → team sequence to show the effect of a withdrawal on billing. Pat approves the representative for team care. Identify its author from `item_id` and `support` and show that the other fact remains private. Promote the team item to the workspace and demote it to the team. Check visibility in all three caches after each decision. Direct workspace approval would merge the two facts and skip the team decision.
- **Erasure ([#490][erase], [#491][team]).** Show the Seal S-12 entity and its description centrally and in the refreshed caches before erasure. After forgetting Alice and pulling again, check both disappear everywhere. Identify the entity separately from the independent spare-part fact mentioning S-12. Check the Alice-linked team rule disappears even for research, Bob's content remains, and billing's pending write is rejected as `forgotten` and removed. An explicit team fact can follow its served user even without a conversation.

## Neo4j setup in 02 and 03

Remove both copies of `reset_neo4j` and all raw database clearing. Start with an empty disposable database and `setup()`. Make reset an explicit opt-in, off by default. Stop before seeding an existing store unless the reader has chosen to reset it. This protects existing work and allows reuse when the embedding dimensions change. After a reset, call `setup()` with the selected embedding settings before writing. The supported `Memory.reset()` requires exclusive access to an initialized writable store. It removes library data and schema while retaining the origin, erasures, tombstones and withdrawals. Never reset a local sync cache. Align the warnings in `examples/README.md`, `connect-neo4j.adoc` and `graph-legs.adoc` with this opt-in behavior.

## Verification during implementation

Run [the notebook suite][runner] with scripted models on Relate (01, 03) and a disposable Neo4j 2026.x database with GDS (02, 03). Check the short path through 01 and reruns separately. The runner starts with an empty database, so it cannot prove an in-place rerun. Compare behavior by sections, source IDs, grants and surviving content. Model wording, entity resolution and graph rankings can vary.

Follow the [examples guide][guide] for saved real-model outputs in a separate recording run. Keep one models cell and one shared call ledger per notebook, a single final `USAGE` line, no local paths or timings and no stale output from the old behavior. No paid calls in tests.

## Evidence from the 1.0 tests

- [Skill jobs][jobs], [publication and grants][publication], [guidance][guidance] and [trace ordering][traces] define the checks for 01 and 02.
- [Reset][reset-tests], [driver ownership and notifications][sessions] and [pair decisions][pairs] cover store use and review.
- [Replayed explicit facts][facts] uses the same Blender B9 example. [Promotion and demotion][moves] distinguish the two publication paths. [Refresh][slices] covers interrupted batches and local erasure.

## Verification question for implementation

Can 03 repeat the complete story after an opt-in Neo4j reset with existing erasure records? Test that scenario on the same disposable database, using fresh local files and the real clock. Distinguish retained deletion evidence from live content in the assertions. If a clean replay requires a fresh database, document the limit and preserve the deletion evidence.

[preview]: https://github.com/neo4j-labs/agent-memory/commit/751781e4ff7ad31623935f7e859a81d05b7a3d5f
[pr]: https://github.com/neo4j-labs/agent-memory/pull/554
[fixes]: https://github.com/neo4j-labs/agent-memory/pull/569
[examples]: https://github.com/neo4j-labs/agent-memory/tree/23e1d3f84b51c228c9d6dcb681ebd98ef9a86651/examples
[base]: https://github.com/neo4j-labs/agent-memory/tree/20645c86febc557aeeaccb692cad5f40a7bf18ee
[skills]: https://github.com/neo4j-labs/agent-memory/issues/501
[budget]: https://github.com/neo4j-labs/agent-memory/issues/502
[reset]: https://github.com/neo4j-labs/agent-memory/issues/505
[driver]: https://github.com/neo4j-labs/agent-memory/issues/504
[refresh]: https://github.com/neo4j-labs/agent-memory/issues/483
[http]: https://github.com/neo4j-labs/agent-memory/issues/545
[curation]: https://github.com/neo4j-labs/agent-memory/issues/495
[erase]: https://github.com/neo4j-labs/agent-memory/issues/490
[team]: https://github.com/neo4j-labs/agent-memory/issues/491
[jobs]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_flush_skills.py
[publication]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_w1_context.py
[guidance]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_guidance_marks.py
[traces]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_context_traces.py
[reset-tests]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_store_reset.py
[sessions]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_neo4j_store_notifications.py
[pairs]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_review_queue.py
[facts]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_curation_proposals.py
[moves]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_curation_moves.py
[slices]: https://github.com/neo4j-labs/agent-memory/blob/20645c86febc557aeeaccb692cad5f40a7bf18ee/tests/test_slice_refresh.py
[runner]: ../../../tests/test_examples.py
[guide]: ../../../examples/README.md
