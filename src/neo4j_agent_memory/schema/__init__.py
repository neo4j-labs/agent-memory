"""Graph schema: one module per schema version, plus setup() and migrate().

The schema changelog is `CHANGELOG.md` in this directory.
"""

from neo4j_agent_memory.schema.manager import (
    CURRENT_VERSION,
    MIGRATIONS,
    PRE_VERSION,
    Migration,
    SchemaStatus,
    migrate,
    setup,
)
from neo4j_agent_memory.schema.ontology import database_ontology

__all__ = [
    "CURRENT_VERSION", "MIGRATIONS", "PRE_VERSION", "Migration", "SchemaStatus", "database_ontology", "migrate", "setup",
]
