// What the decorator left in memory.rl for the scripts of the guide "Record an agent's calls as a
// trace". The statements under each step are recorded by docs/tools/record_steps.py from the script
// it names: edit the caption, not the statements, and record again.
// step agent.py: agent.py: one call of plan_day_trip() is one trace, with one step for each call of a tool-wrapped function (four), each step with its tool call and the shared Tool node; the failed booking is a call with status error, and pay's call stores no arguments and no result.
CREATE (n0:PipelineMeta {id: "store", origin: "store:c4eab34d-875e-57fe-83d3-30f25b15a3b2", workspaceId: ""}),
       (n1:PipelineMeta {embeddingDimensions: 1536, id: "schema", schemaVersion: 2, workspaceId: ""}),
       (n3:Conversation {createdAt: datetime('2026-12-14T02:33:32.519854Z'), id: "day-trip", space: "user:bob", updatedAt: datetime('2026-12-14T02:33:32.519854Z'), userId: "bob"}),
       (n4:ReasoningTrace {completedAt: datetime('2026-12-14T02:33:32.538009Z'), conversationId: "day-trip", id: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100", outcome: "Booked two tickets for Pena Palace on 13 May (PP-4471).", space: "user:bob", startedAt: datetime('2026-12-14T02:33:32.519854Z'), success: true, task: "Book Pena Palace in Sintra for 12 May", updatedAt: datetime('2026-12-14T02:33:32.538009Z'), userId: "bob"}),
       (n6:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.522519Z'), id: "da6685dd-a0c1-59a3-8984-75e0ba557946", space: "user:bob", stepNumber: 1, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n8:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.524532Z'), durationMs: 0, id: "76bc2812-cd98-5d53-b084-1dfd5fb0bc46", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\"}", output: "[\"12 May\", \"13 May\"]", payloadFormat: "json", space: "user:bob", status: "success", stepId: "da6685dd-a0c1-59a3-8984-75e0ba557946", toolName: "find_tickets"}),
       (n9:Tool {createdAt: datetime('2026-12-14T02:33:32.524532Z'), lastUsedAt: datetime('2026-12-14T02:33:32.524532Z'), name: "find_tickets", toolName: "find_tickets"}),
       (n11:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.526347Z'), id: "ae4c89b0-8ad7-5200-ba52-c5535493a157", space: "user:bob", stepNumber: 2, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n13:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.528319Z'), durationMs: 0, error: "SoldOut: Pena Palace is sold out on 12 May", id: "8a445fd7-ab7e-551b-9b38-ebab2ba37717", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", space: "user:bob", status: "error", stepId: "ae4c89b0-8ad7-5200-ba52-c5535493a157", toolName: "book_tickets"}),
       (n14:Tool {createdAt: datetime('2026-12-14T02:33:32.528319Z'), lastUsedAt: datetime('2026-12-14T02:33:32.532177Z'), name: "book_tickets", toolName: "book_tickets"}),
       (n16:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.530185Z'), id: "3d57c251-ff95-51cd-a19e-95159b44cfa4", space: "user:bob", stepNumber: 3, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n18:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.532177Z'), durationMs: 0, id: "708cbb85-90a0-5b5b-832f-08c45cb1ad7f", input: "{\"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", output: "{\"confirmation\": \"PP-4471\", \"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", space: "user:bob", status: "success", stepId: "3d57c251-ff95-51cd-a19e-95159b44cfa4", toolName: "book_tickets"}),
       (n20:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.534131Z'), id: "8c065166-b29a-5ae4-b3fe-b4d7ddc51ae1", space: "user:bob", stepNumber: 4, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n22:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.536044Z'), durationMs: 0, id: "1aadb88e-a231-529d-b726-4f0919623889", input: "{}", payloadFormat: "json", space: "user:bob", status: "success", stepId: "8c065166-b29a-5ae4-b3fe-b4d7ddc51ae1", toolName: "pay"}),
       (n23:Tool {createdAt: datetime('2026-12-14T02:33:32.536044Z'), lastUsedAt: datetime('2026-12-14T02:33:32.536044Z'), name: "pay", toolName: "pay"}),
       (n3)-[:HAS_TRACE]->(n4),
       (n4)-[:HAS_STEP {order: 1}]->(n6),
       (n3)-[:HAS_STEP]->(n6),
       (n6)-[:USED_TOOL]->(n8),
       (n8)-[:INSTANCE_OF]->(n9),
       (n4)-[:HAS_STEP {order: 2}]->(n11),
       (n3)-[:HAS_STEP]->(n11),
       (n11)-[:USED_TOOL]->(n13),
       (n13)-[:INSTANCE_OF]->(n14),
       (n4)-[:HAS_STEP {order: 3}]->(n16),
       (n3)-[:HAS_STEP]->(n16),
       (n16)-[:USED_TOOL]->(n18),
       (n18)-[:INSTANCE_OF]->(n14),
       (n4)-[:HAS_STEP {order: 4}]->(n20),
       (n3)-[:HAS_STEP]->(n20),
       (n20)-[:USED_TOOL]->(n22),
       (n22)-[:INSTANCE_OF]->(n23);
// step failing_run.py: failing_run.py: a run that raised: a second trace, completed with the exception as its outcome and success false, and its one tool call with status error.
MATCH (n3:Conversation {createdAt: datetime('2026-12-14T02:33:32.519854Z'), id: "day-trip", space: "user:bob", updatedAt: datetime('2026-12-14T02:33:32.519854Z'), userId: "bob"}),
      (n9:Tool {createdAt: datetime('2026-12-14T02:33:32.524532Z'), lastUsedAt: datetime('2026-12-14T02:33:32.524532Z'), name: "find_tickets", toolName: "find_tickets"})
CREATE (n26:ReasoningTrace {completedAt: datetime('2026-12-14T02:33:32.764983Z'), conversationId: "day-trip", id: "b99fe3e9-1940-550d-84d8-bfbf0925a823", outcome: "ConnectionError: the ticket service is not answering", space: "user:bob", startedAt: datetime('2026-12-14T02:33:32.756079Z'), success: false, task: "Book Monserrate Palace for 14 May", updatedAt: datetime('2026-12-14T02:33:32.764983Z'), userId: "bob"}),
       (n28:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.759790Z'), id: "fb87211f-4fc4-5bc4-8003-89fbeba68741", space: "user:bob", stepNumber: 1, traceId: "b99fe3e9-1940-550d-84d8-bfbf0925a823"}),
       (n30:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-14T02:33:32.762379Z'), durationMs: 0, error: "ConnectionError: the ticket service is not answering", id: "6d6f7d17-0def-5fc3-a0a4-55f992b223ff", input: "{\"day\": \"14 May\", \"site\": \"Monserrate Palace\"}", payloadFormat: "json", space: "user:bob", status: "error", stepId: "fb87211f-4fc4-5bc4-8003-89fbeba68741", toolName: "find_tickets"}),
       (n3)-[:HAS_TRACE]->(n26),
       (n26)-[:HAS_STEP {order: 1}]->(n28),
       (n3)-[:HAS_STEP]->(n28),
       (n28)-[:USED_TOOL]->(n30),
       (n30)-[:INSTANCE_OF]->(n9)
SET n3.updatedAt = datetime('2026-12-14T02:33:32.756079Z')
SET n9.lastUsedAt = datetime('2026-12-14T02:33:32.762379Z');
