"""Regression tests for issue #77: direct statements need entity links."""

from __future__ import annotations

import pytest

from neo4j_agent_memory.graph import queries

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_fact_links_subject_and_object_and_get_context_reads_them(
    clean_memory_client,
):
    """A direct fact write creates resolved entities and returns them in context."""
    long_term = clean_memory_client.long_term
    fact = await long_term.add_fact(
        "Daniel",
        "likes",
        "tea",
        generate_embedding=False,
    )

    daniel = await long_term.get_entity_by_name("Daniel")
    tea = await long_term.get_entity_by_name("tea")
    assert daniel is not None and daniel.type == "PERSON"
    assert tea is not None and tea.type == "OBJECT"

    rows = await clean_memory_client.query.cypher(
        queries.GET_ENTITY_STATEMENTS,
        {"entity_ids": [str(daniel.id)]},
    )
    assert [node["id"] for node in rows[0]["facts"]] == [str(fact.id)]

    context = await long_term.get_context("Daniel")
    assert "Daniel" in context
    assert "Daniel likes tea" in context


async def test_preference_subject_and_object_use_about_links(clean_memory_client):
    """Explicit preference references use ABOUT without changing APPLIES_TO."""
    long_term = clean_memory_client.long_term
    preference = await long_term.add_preference(
        "beverage",
        "Daniel likes tea",
        subject="Daniel",
        object_value="tea",
        generate_embedding=False,
    )

    daniel = await long_term.get_entity_by_name("Daniel")
    assert daniel is not None
    rows = await clean_memory_client.query.cypher(
        queries.GET_ENTITY_STATEMENTS,
        {"entity_ids": [str(daniel.id)]},
    )
    assert [node["id"] for node in rows[0]["preferences"]] == [str(preference.id)]


async def test_fact_type_overrides_use_the_normal_entity_write_path(clean_memory_client):
    """Callers can override the default subject/object types for generic triples."""
    long_term = clean_memory_client.long_term
    await long_term.add_fact(
        "Acme",
        "employs",
        "Daniel",
        subject_type="ORGANIZATION",
        object_type="PERSON",
        generate_embedding=False,
    )

    acme = await long_term.get_entity_by_name("Acme")
    daniel = await long_term.get_entity_by_name("Daniel")
    assert acme is not None and acme.type == "ORGANIZATION"
    assert daniel is not None and daniel.type == "PERSON"
