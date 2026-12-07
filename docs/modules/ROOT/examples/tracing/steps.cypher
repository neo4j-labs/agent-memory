// What the decorator left in memory.rl for the scripts of the guide "Record an agent's calls as a
// trace". The statements under each step are recorded by docs/tools/record_steps.py from the script
// it names: edit the caption, not the statements, and record again.
// step agent.py: agent.py: one call of plan_day_trip() is one trace, with one step for each call of a tool-wrapped function (four), each step with its tool call and the shared Tool node; the failed booking is a call with status error, and pay's call stores no arguments and no result.
CREATE (n0:PipelineMeta {embeddingDimensions: 1536, id: "schema", schemaDraft: 1, schemaVersion: 2, workspaceId: ""}),
       (n1:Conversation {createdAt: datetime('2026-12-06T14:29:26.946813Z'), id: "day-trip", updatedAt: datetime('2026-12-06T14:29:26.946813Z'), userId: "bob"}),
       (n2:ReasoningTrace {completedAt: datetime('2026-12-06T14:29:26.956410Z'), conversationId: "day-trip", id: "c4eab34d-875e-57fe-83d3-30f25b15a3b2", outcome: "Booked two tickets for Pena Palace on 13 May (PP-4471).", startedAt: datetime('2026-12-06T14:29:26.946813Z'), success: true, task: "Book Pena Palace in Sintra for 12 May", updatedAt: datetime('2026-12-06T14:29:26.956410Z'), userId: "bob"}),
       (n3:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.948512Z'), id: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100", stepNumber: 1, traceId: "c4eab34d-875e-57fe-83d3-30f25b15a3b2"}),
       (n4:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.949629Z'), durationMs: 0, id: "da6685dd-a0c1-59a3-8984-75e0ba557946", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\"}", output: "[\"12 May\", \"13 May\"]", payloadFormat: "json", status: "success", stepId: "f8a43fc9-6e15-5da4-a7f6-32443ae6e100", toolName: "find_tickets"}),
       (n5:Tool {createdAt: datetime('2026-12-06T14:29:26.949629Z'), lastUsedAt: datetime('2026-12-06T14:29:26.949629Z'), name: "find_tickets", toolName: "find_tickets"}),
       (n6:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.950725Z'), id: "76bc2812-cd98-5d53-b084-1dfd5fb0bc46", stepNumber: 2, traceId: "c4eab34d-875e-57fe-83d3-30f25b15a3b2"}),
       (n7:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.951677Z'), durationMs: 0, error: "SoldOut: Pena Palace is sold out on 12 May", id: "ae4c89b0-8ad7-5200-ba52-c5535493a157", input: "{\"day\": \"12 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", status: "error", stepId: "76bc2812-cd98-5d53-b084-1dfd5fb0bc46", toolName: "book_tickets"}),
       (n8:Tool {createdAt: datetime('2026-12-06T14:29:26.951677Z'), lastUsedAt: datetime('2026-12-06T14:29:26.953457Z'), name: "book_tickets", toolName: "book_tickets"}),
       (n9:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.952575Z'), id: "8a445fd7-ab7e-551b-9b38-ebab2ba37717", stepNumber: 3, traceId: "c4eab34d-875e-57fe-83d3-30f25b15a3b2"}),
       (n10:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.953457Z'), durationMs: 0, id: "3d57c251-ff95-51cd-a19e-95159b44cfa4", input: "{\"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", output: "{\"confirmation\": \"PP-4471\", \"day\": \"13 May\", \"site\": \"Pena Palace\", \"tickets\": 2}", payloadFormat: "json", status: "success", stepId: "8a445fd7-ab7e-551b-9b38-ebab2ba37717", toolName: "book_tickets"}),
       (n11:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.954578Z'), id: "708cbb85-90a0-5b5b-832f-08c45cb1ad7f", stepNumber: 4, traceId: "c4eab34d-875e-57fe-83d3-30f25b15a3b2"}),
       (n12:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:26.955512Z'), durationMs: 0, id: "8c065166-b29a-5ae4-b3fe-b4d7ddc51ae1", input: "{}", payloadFormat: "json", status: "success", stepId: "708cbb85-90a0-5b5b-832f-08c45cb1ad7f", toolName: "pay"}),
       (n13:Tool {createdAt: datetime('2026-12-06T14:29:26.955512Z'), lastUsedAt: datetime('2026-12-06T14:29:26.955512Z'), name: "pay", toolName: "pay"}),
       (n1)-[:HAS_TRACE]->(n2),
       (n2)-[:HAS_STEP {order: 1}]->(n3),
       (n1)-[:HAS_STEP]->(n3),
       (n3)-[:USED_TOOL]->(n4),
       (n4)-[:INSTANCE_OF]->(n5),
       (n2)-[:HAS_STEP {order: 2}]->(n6),
       (n1)-[:HAS_STEP]->(n6),
       (n6)-[:USED_TOOL]->(n7),
       (n7)-[:INSTANCE_OF]->(n8),
       (n2)-[:HAS_STEP {order: 3}]->(n9),
       (n1)-[:HAS_STEP]->(n9),
       (n9)-[:USED_TOOL]->(n10),
       (n10)-[:INSTANCE_OF]->(n8),
       (n2)-[:HAS_STEP {order: 4}]->(n11),
       (n1)-[:HAS_STEP]->(n11),
       (n11)-[:USED_TOOL]->(n12),
       (n12)-[:INSTANCE_OF]->(n13);
// step failing_run.py: failing_run.py: a run that raised: a second trace, completed with the exception as its outcome and success false, and its one tool call with status error.
MATCH (n1:Conversation {createdAt: datetime('2026-12-06T14:29:26.946813Z'), id: "day-trip", updatedAt: datetime('2026-12-06T14:29:26.946813Z'), userId: "bob"}),
      (n5:Tool {createdAt: datetime('2026-12-06T14:29:26.949629Z'), lastUsedAt: datetime('2026-12-06T14:29:26.949629Z'), name: "find_tickets", toolName: "find_tickets"})
CREATE (n14:ReasoningTrace {completedAt: datetime('2026-12-06T14:29:27.129090Z'), conversationId: "day-trip", id: "1aadb88e-a231-529d-b726-4f0919623889", outcome: "ConnectionError: the ticket service is not answering", startedAt: datetime('2026-12-06T14:29:27.122495Z'), success: false, task: "Book Monserrate Palace for 14 May", updatedAt: datetime('2026-12-06T14:29:27.129090Z'), userId: "bob"}),
       (n15:AgentStep {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:27.125498Z'), id: "b99fe3e9-1940-550d-84d8-bfbf0925a823", stepNumber: 1, traceId: "1aadb88e-a231-529d-b726-4f0919623889"}),
       (n16:ToolCall {conversationId: "day-trip", createdAt: datetime('2026-12-06T14:29:27.126975Z'), durationMs: 0, error: "ConnectionError: the ticket service is not answering", id: "fb87211f-4fc4-5bc4-8003-89fbeba68741", input: "{\"day\": \"14 May\", \"site\": \"Monserrate Palace\"}", payloadFormat: "json", status: "error", stepId: "b99fe3e9-1940-550d-84d8-bfbf0925a823", toolName: "find_tickets"}),
       (n1)-[:HAS_TRACE]->(n14),
       (n14)-[:HAS_STEP {order: 1}]->(n15),
       (n1)-[:HAS_STEP]->(n15),
       (n15)-[:USED_TOOL]->(n16),
       (n16)-[:INSTANCE_OF]->(n5)
SET n1.updatedAt = datetime('2026-12-06T14:29:27.122495Z')
SET n5.lastUsedAt = datetime('2026-12-06T14:29:27.126975Z');
