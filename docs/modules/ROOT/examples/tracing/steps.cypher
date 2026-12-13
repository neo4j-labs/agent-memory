// What the decorator left in memory.rl for the scripts of the guide "Record an agent's calls as a
// trace". The statements under each step are recorded by docs/tools/record_steps.py from the script
// it names: edit the caption, not the statements, and record again.
// step agent.py: agent.py: one call of plan_day_trip() is one trace, with one step for each call of a tool-wrapped function (four), each step with its tool call and the shared Tool node; the failed booking is a call with status error, and pay's call stores no arguments and no result.
CREATE (n0:PipelineMeta {id: "store", origin: "store:c4eab34d-875e-57fe-83d3-30f25b15a3b2", workspaceId: ""}),
       (n1:PipelineMeta {embeddingDimensions: 1536, id: "schema", schemaDraft: 16, schemaVersion: 2, workspaceId: ""}),
       (n2:Conversation {createdAt: datetime('2026-12-13T00:15:01.709603Z'), id: "day-trip", space: "user:bob", updatedAt: datetime('2026-12-13T00:15:01.709603Z'), userId: "bob"}),
       (n3:ReasoningTrace {completedAt: datetime('2026-12-13T00:15:01.730188Z'), conversationId: "day-trip", id: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100", outcome: "Booked two tickets for Pena Palace on 13 May (PP-4471).", space: "user:bob", startedAt: datetime('2026-12-13T00:15:01.709603Z'), success: true, task: "Book Pena Palace in Sintra for 12 May", updatedAt: datetime('2026-12-13T00:15:01.730188Z'), userId: "bob"}),
       (n4:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.712286Z'), id: "da6685dd-a0c1-59a3-8984-75e0ba557946", space: "user:bob", stepNumber: 1, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n5:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.714565Z'), durationMs: 0, id: "76bc2812-cd98-5d53-b084-1dfd5fb0bc46", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\"}", output: "[\"12 May\", \"13 May\"]", payloadFormat: "json", space: "user:bob", status: "success", stepId: "da6685dd-a0c1-59a3-8984-75e0ba557946", toolName: "find_tickets"}),
       (n6:Tool {createdAt: datetime('2026-12-13T00:15:01.714565Z'), lastUsedAt: datetime('2026-12-13T00:15:01.714565Z'), name: "find_tickets", toolName: "find_tickets"}),
       (n7:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.716610Z'), id: "ae4c89b0-8ad7-5200-ba52-c5535493a157", space: "user:bob", stepNumber: 2, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n8:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.718447Z'), durationMs: 0, error: "SoldOut: Pena Palace is sold out on 12 May", id: "8a445fd7-ab7e-551b-9b38-ebab2ba37717", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", space: "user:bob", status: "error", stepId: "ae4c89b0-8ad7-5200-ba52-c5535493a157", toolName: "book_tickets"}),
       (n9:Tool {createdAt: datetime('2026-12-13T00:15:01.718447Z'), lastUsedAt: datetime('2026-12-13T00:15:01.722108Z'), name: "book_tickets", toolName: "book_tickets"}),
       (n10:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.720233Z'), id: "3d57c251-ff95-51cd-a19e-95159b44cfa4", space: "user:bob", stepNumber: 3, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n11:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.722108Z'), durationMs: 0, id: "708cbb85-90a0-5b5b-832f-08c45cb1ad7f", input: "{\"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", output: "{\"confirmation\": \"PP-4471\", \"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", space: "user:bob", status: "success", stepId: "3d57c251-ff95-51cd-a19e-95159b44cfa4", toolName: "book_tickets"}),
       (n12:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.724044Z'), id: "8c065166-b29a-5ae4-b3fe-b4d7ddc51ae1", space: "user:bob", stepNumber: 4, traceId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100"}),
       (n13:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.727164Z'), durationMs: 0, id: "1aadb88e-a231-529d-b726-4f0919623889", input: "{}", payloadFormat: "json", space: "user:bob", status: "success", stepId: "8c065166-b29a-5ae4-b3fe-b4d7ddc51ae1", toolName: "pay"}),
       (n14:Tool {createdAt: datetime('2026-12-13T00:15:01.727164Z'), lastUsedAt: datetime('2026-12-13T00:15:01.727164Z'), name: "pay", toolName: "pay"}),
       (n2)-[:HAS_TRACE]->(n3),
       (n3)-[:HAS_STEP {order: 1}]->(n4),
       (n2)-[:HAS_STEP]->(n4),
       (n4)-[:USED_TOOL]->(n5),
       (n5)-[:INSTANCE_OF]->(n6),
       (n3)-[:HAS_STEP {order: 2}]->(n7),
       (n2)-[:HAS_STEP]->(n7),
       (n7)-[:USED_TOOL]->(n8),
       (n8)-[:INSTANCE_OF]->(n9),
       (n3)-[:HAS_STEP {order: 3}]->(n10),
       (n2)-[:HAS_STEP]->(n10),
       (n10)-[:USED_TOOL]->(n11),
       (n11)-[:INSTANCE_OF]->(n9),
       (n3)-[:HAS_STEP {order: 4}]->(n12),
       (n2)-[:HAS_STEP]->(n12),
       (n12)-[:USED_TOOL]->(n13),
       (n13)-[:INSTANCE_OF]->(n14);
// step failing_run.py: failing_run.py: a run that raised: a second trace, completed with the exception as its outcome and success false, and its one tool call with status error.
MATCH (n2:Conversation {createdAt: datetime('2026-12-13T00:15:01.709603Z'), id: "day-trip", space: "user:bob", updatedAt: datetime('2026-12-13T00:15:01.709603Z'), userId: "bob"}),
      (n6:Tool {createdAt: datetime('2026-12-13T00:15:01.714565Z'), lastUsedAt: datetime('2026-12-13T00:15:01.714565Z'), name: "find_tickets", toolName: "find_tickets"})
CREATE (n15:ReasoningTrace {completedAt: datetime('2026-12-13T00:15:01.959202Z'), conversationId: "day-trip", id: "b99fe3e9-1940-550d-84d8-bfbf0925a823", outcome: "ConnectionError: the ticket service is not answering", space: "user:bob", startedAt: datetime('2026-12-13T00:15:01.951523Z'), success: false, task: "Book Monserrate Palace for 14 May", updatedAt: datetime('2026-12-13T00:15:01.959202Z'), userId: "bob"}),
       (n16:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.954296Z'), id: "fb87211f-4fc4-5bc4-8003-89fbeba68741", space: "user:bob", stepNumber: 1, traceId: "b99fe3e9-1940-550d-84d8-bfbf0925a823"}),
       (n17:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-13T00:15:01.956639Z'), durationMs: 0, error: "ConnectionError: the ticket service is not answering", id: "6d6f7d17-0def-5fc3-a0a4-55f992b223ff", input: "{\"day\": \"14 May\", \"site\": \"Monserrate Palace\"}", payloadFormat: "json", space: "user:bob", status: "error", stepId: "fb87211f-4fc4-5bc4-8003-89fbeba68741", toolName: "find_tickets"}),
       (n2)-[:HAS_TRACE]->(n15),
       (n15)-[:HAS_STEP {order: 1}]->(n16),
       (n2)-[:HAS_STEP]->(n16),
       (n16)-[:USED_TOOL]->(n17),
       (n17)-[:INSTANCE_OF]->(n6)
SET n2.updatedAt = datetime('2026-12-13T00:15:01.951523Z')
SET n6.lastUsedAt = datetime('2026-12-13T00:15:01.956639Z');
