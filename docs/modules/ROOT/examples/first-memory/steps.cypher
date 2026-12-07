// The three programs of the tutorial "Your first memory", and what each left in memory.rl.
// The statements under each step are recorded by docs/tools/record_steps.py from the script the
// step names: edit the captions, not the statements, and record again.
// step remember.py: remember.py: setup() records the schema in a PipelineMeta node, and remember() stores Alice's conversation and its four messages.
CREATE (n0:PipelineMeta {embeddingDimensions: 1536, id: "schema", schemaDraft: 1, schemaVersion: 2, workspaceId: ""}),
       (n1:Conversation {createdAt: datetime('2026-12-06T14:29:25.740653Z'), id: "trip-planning", updatedAt: datetime('2026-12-06T14:29:25.740653Z'), userId: "alice"}),
       (n2:Message {content: "I'm planning a trip to Lisbon in May with my partner Bob.", conversationId: "trip-planning", createdAt: datetime('2026-12-06T14:29:25.740653Z'), extractionStatus: "pending", id: "alice-trip-1", index: 0, ingestedAt: datetime('2026-12-06T14:29:25.740653Z'), metadata: "{}", role: "user", userId: "alice"}),
       (n3:Message {content: "Lovely. What budget do you have in mind?", conversationId: "trip-planning", createdAt: datetime('2026-12-06T14:29:25.740653Z'), extractionStatus: "pending", id: "alice-trip-2", index: 1, ingestedAt: datetime('2026-12-06T14:29:25.740653Z'), metadata: "{}", role: "assistant", userId: "alice"}),
       (n4:Message {content: "Our budget is $6,200, and we would like a hotel near the river.", conversationId: "trip-planning", createdAt: datetime('2026-12-06T14:29:25.740653Z'), extractionStatus: "pending", id: "alice-trip-3", index: 2, ingestedAt: datetime('2026-12-06T14:29:25.740653Z'), metadata: "{}", role: "user", userId: "alice"}),
       (n5:Message {content: "Noted: Lisbon in May for two, $6,200, a hotel by the river.", conversationId: "trip-planning", createdAt: datetime('2026-12-06T14:29:25.740653Z'), extractionStatus: "pending", id: "alice-trip-4", index: 3, ingestedAt: datetime('2026-12-06T14:29:25.740653Z'), metadata: "{}", role: "assistant", userId: "alice"}),
       (n1)-[:HAS_MESSAGE]->(n2),
       (n1)-[:HAS_MESSAGE]->(n3),
       (n1)-[:HAS_MESSAGE]->(n4),
       (n1)-[:HAS_MESSAGE]->(n5);
// step search.py: search.py: search() only reads the memory. It adds nothing to the graph.
// step context.py: context.py: context() only reads too. The graph is as Step 1 left it.
