"""Shape checks on schema version 1. These need no database.

Whether the statements run is checked against real engines by spike S1, and
whether the NAMS baseline is still current by scripts/check_nams_parity.py.
"""

import re

from neo4j_agent_memory.schema import v1

DIMS = 1536


def names(statements):
    found = [re.search(r"(?:INDEX|CONSTRAINT) (\w+)", s).group(1) for s in statements]
    assert len(found) == len(statements)
    return found


def test_nams_baseline_has_the_transcribed_counts():
    assert len(v1.NAMS_NODE_STATEMENTS) == 50
    assert len(v1.NAMS_VECTOR_INDEX_SPECS) == 7
    assert len(v1.nams_statements(DIMS)) == 59


def test_every_create_statement_is_idempotent():
    for statement in v1.fresh_store_statements(DIMS):
        assert " IF NOT EXISTS " in statement, statement


def test_fresh_store_names_are_unique():
    found = names(v1.fresh_store_statements(DIMS))
    assert len(found) == len(set(found))


def test_vector_statements_carry_the_dimension():
    for statement in v1.scoped_vector_index_statements(DIMS):
        assert f"`vector.dimensions`: {DIMS}" in statement


def test_every_nams_vector_index_is_redeclared_with_scope_filters():
    scoped = v1.scoped_vector_index_statements(DIMS)
    for name, on, prop in v1.NAMS_VECTOR_INDEX_SPECS:
        (statement,) = [s for s in scoped if f"INDEX {name} " in s]
        assert f"FOR ({on}) ON ({prop})" in statement
        variable = on.split(":")[0]
        for filtered in v1.SCOPE_FILTERS[name]:
            assert f"{variable}.{filtered}" in statement.split("WITH [")[1].split("]")[0]


def test_upgrade_drops_exactly_the_indexes_it_recreates():
    statements = v1.upgrade_from_nams_statements(DIMS)
    dropped = [s.split()[2] for s in statements if s.startswith("DROP INDEX")]
    assert dropped == [name for name, _, _ in v1.NAMS_VECTOR_INDEX_SPECS]
    created = names([s for s in statements if s.startswith("CREATE VECTOR")])
    assert set(dropped) <= set(created)


def test_core_labels_do_not_collide_with_nams_labels():
    assert not set(v1.CORE_LABELS) & set(v1.NAMS_LABELS)
    assert not set(v1.CORE_RELATIONSHIP_TYPES) & set(v1.NAMS_RELATIONSHIP_TYPES)


def test_the_declarations_are_what_the_statements_create():
    """Every statement is generated from a declared SchemaObject: the names, in order, and the
    kind (a constraint or an index) match what the statement creates."""
    statements = v1.fresh_store_statements(DIMS)
    assert names(statements) == [o.name for o in v1.SCHEMA_OBJECTS]
    for o, statement in zip(v1.SCHEMA_OBJECTS, statements):
        assert statement.startswith("CREATE CONSTRAINT " if o.constraint else "CREATE "), statement
        assert ("CONSTRAINT" in statement) == o.constraint
    assert v1.DECLARED_INDEXES | v1.DECLARED_CONSTRAINTS == set(names(statements))
    assert v1.DECLARED_CONSTRAINTS == {"pipeline_meta_key", "entity_key", "statement_id"}
    assert v1.FULLTEXT_PROPERTIES == {
        "idx_entity_fulltext": ("name", "description"),
        "idx_message_fulltext": ("content",),
        "idx_statement_fulltext": ("text",),
        "idx_skill_fulltext": ("name", "description"),
    }


def test_every_kind_is_declared_and_rendered():
    """Each SchemaKind has a declared object, and every object's kind is a SchemaKind."""
    assert {o.kind for o in v1.SCHEMA_OBJECTS} == set(v1.SchemaKind)
    assert all(isinstance(o.kind, v1.SchemaKind) for o in v1.SCHEMA_OBJECTS)
