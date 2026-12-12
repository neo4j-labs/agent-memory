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
    assert fact.linking_results["subject"].entity_id == daniel.id
    assert fact.linking_results["subject"].linked is True
    assert fact.linking_results["object"].entity_id == tea.id
    assert fact.linking_results["object"].linked is True
    assert fact.metadata == {}
    assert "linking_results" not in fact.model_dump()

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
    tea = await long_term.get_entity_by_name("tea")
    assert daniel is not None
    assert tea is not None
    assert preference.linking_results["subject"].entity_id == daniel.id
    assert preference.linking_results["object"].entity_id == tea.id
    assert all(result.linked for result in preference.linking_results.values())
    assert preference.metadata == {}
    assert "linking_results" not in preference.model_dump()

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


async def test_preference_without_references_reports_not_requested(clean_memory_client):
    """An omitted reference is not an unsuccessful entity-resolution attempt."""
    preference = await clean_memory_client.long_term.add_preference(
        "interface",
        "Prefers dark mode",
        generate_embedding=False,
    )

    assert set(preference.linking_results) == {"subject", "object"}
    for result in preference.linking_results.values():
        assert result.as_response() == {
            "name": None,
            "id": None,
            "linked": False,
            "reason": "not_requested",
        }


async def test_deduplicated_statements_still_return_linking_results(clean_memory_client):
    """Dedup hits expose the same linking feedback as newly created statements."""
    long_term = clean_memory_client.long_term
    first_fact = await long_term.add_fact("Dedup Person", "likes", "Dedup Tea")
    second_fact = await long_term.add_fact("Dedup Person", "likes", "Dedup Tea")
    assert second_fact.id == first_fact.id
    assert second_fact.metadata["deduplicated"] is True
    assert all(result.linked for result in second_fact.linking_results.values())
    assert all(result.entity_id is not None for result in second_fact.linking_results.values())

    first_preference = await long_term.add_preference(
        "beverage",
        "Dedup Person likes Dedup Tea",
        subject="Dedup Person",
        object_value="Dedup Tea",
    )
    second_preference = await long_term.add_preference(
        "beverage",
        "Dedup Person likes Dedup Tea",
        subject="Dedup Person",
        object_value="Dedup Tea",
    )
    assert second_preference.id == first_preference.id
    assert second_preference.metadata["deduplicated"] is True
    assert all(result.linked for result in second_preference.linking_results.values())
    assert all(
        result.entity_id is not None for result in second_preference.linking_results.values()
    )


async def test_partial_linking_failure_is_visible_to_direct_callers(
    clean_memory_client, monkeypatch
):
    """A stored statement reports a failed link instead of hiding the error."""
    long_term = clean_memory_client.long_term
    create_entity = long_term._create_statement_entity

    async def fail_for_tea(name, entity_type, *, generate_embedding):
        if name == "tea":
            raise RuntimeError("simulated link failure")
        return await create_entity(
            name,
            entity_type,
            generate_embedding=generate_embedding,
        )

    monkeypatch.setattr(long_term, "_create_statement_entity", fail_for_tea)
    fact = await long_term.add_fact("Daniel", "likes", "tea", generate_embedding=False)

    assert fact.linking_results["subject"].linked is True
    assert fact.linking_results["object"].as_response() == {
        "name": "tea",
        "id": None,
        "linked": False,
        "reason": "linking_failed",
    }
    assert fact.metadata == {}
