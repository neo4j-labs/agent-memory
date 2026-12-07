"""The write path: `flush()`'s stage runner and the stages it runs.

Nothing here is imported by `import neo4j_agent_memory`, by `Memory(...)`, or by
`flush()` with every stage off (ADR 0073); `Memory.flush()` imports
`write.runner` only when a stage is enabled.
"""
