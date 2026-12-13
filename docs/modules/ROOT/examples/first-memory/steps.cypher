// The three programs of the tutorial "Your first memory", and what each left in memory.rl.
// The statements under each step are recorded by docs/tools/record_steps.py from the script the
// step names: edit the captions, not the statements, and record again.
// step remember.py: remember.py: setup() records the schema in a PipelineMeta node, and remember() stores Alice's conversation and its four messages.
CREATE (n0:PipelineMeta {id: "store", origin: "store:c4eab34d-875e-57fe-83d3-30f25b15a3b2", workspaceId: ""}),
       (n1:PipelineMeta {embeddingDimensions: 1536, id: "schema", schemaDraft: 18, schemaVersion: 2, workspaceId: ""}),
       (n2:Conversation {createdAt: datetime('2026-12-13T06:49:55.886690Z'), id: "trip-planning", space: "user:alice", updatedAt: datetime('2026-12-13T06:49:55.886690Z'), userId: "alice"}),
       (n3:Message {content: "I'm planning a trip to Lisbon in May with my partner Bob.", conversationId: "trip-planning", createdAt: datetime('2026-12-13T06:49:55.886690Z'), extractionStatus: "pending", id: "alice-trip-1", index: 0, ingestedAt: datetime('2026-12-13T06:49:55.886690Z'), metadata: "{}", role: "user", space: "user:alice", userId: "alice"}),
       (n4:Message {content: "Lovely. What budget do you have in mind?", conversationId: "trip-planning", createdAt: datetime('2026-12-13T06:49:55.886690Z'), extractionStatus: "pending", id: "alice-trip-2", index: 1, ingestedAt: datetime('2026-12-13T06:49:55.886690Z'), metadata: "{}", role: "assistant", space: "user:alice", userId: "alice"}),
       (n5:Message {content: "Our budget is $6,200, and we would like a hotel near the river.", conversationId: "trip-planning", createdAt: datetime('2026-12-13T06:49:55.886690Z'), extractionStatus: "pending", id: "alice-trip-3", index: 2, ingestedAt: datetime('2026-12-13T06:49:55.886690Z'), metadata: "{}", role: "user", space: "user:alice", userId: "alice"}),
       (n6:Message {content: "Noted: Lisbon in May for two, $6,200, a hotel by the river.", conversationId: "trip-planning", createdAt: datetime('2026-12-13T06:49:55.886690Z'), extractionStatus: "pending", id: "alice-trip-4", index: 3, ingestedAt: datetime('2026-12-13T06:49:55.886690Z'), metadata: "{}", role: "assistant", space: "user:alice", userId: "alice"}),
       (n2)-[:HAS_MESSAGE]->(n3),
       (n2)-[:HAS_MESSAGE]->(n4),
       (n2)-[:HAS_MESSAGE]->(n5),
       (n2)-[:HAS_MESSAGE]->(n6);
// step search.py: search.py: search() only reads the memory. It adds nothing to the graph.
// step context.py: context.py: context() only reads too. The graph is as Step 1 left it.
