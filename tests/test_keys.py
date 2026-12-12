"""The entity key and its forms: the three-part user key, conversation keys (ADR 0154), and
property-qualified keys (ADR 0089)."""

from __future__ import annotations

import uuid

import pytest

from neo4j_agent_memory import Scope
from neo4j_agent_memory.keys import derived_id, entity_key, normalise_name, relation_type, sanitise_relation
from neo4j_agent_memory.schema.v1 import NAMS_DEFAULT_ALLOWED_RELATIONS

# The examples in NAMS's own documentation of its name normalisation.
NAMES = [
    ("Apple Inc.", "apple"),
    ("Apple, Inc", "apple"),
    ("Apple", "apple"),
    ("  Apple Inc ", "apple"),
    ("the Massachusetts Institute of Technology", "massachusetts institute of technology"),
    ("The Who", "the who"),
    ("Coca-Cola", "coca-cola"),
    ("Café   de 世界", "café de 世界"),
    ("Acme Corp", "acme"),
]


@pytest.mark.parametrize("name, norm", NAMES)
def test_names_normalise_as_nams_normalises_them(name, norm):
    assert normalise_name(name) == norm


def test_entity_key_is_user_type_and_normalised_name():
    assert entity_key(Scope("alice", conversation_id="c1"), "PERSON", "The Grace Hopper Group") == (
        "alice|person|grace hopper group"
    )
    assert entity_key(Scope(""), "Organization", "Acme Corp") == "|organization|acme"
    with pytest.raises(ValueError):
        entity_key(Scope("alice"), "PERSON", "...")


@pytest.mark.parametrize(
    "a, b",
    [
        ((Scope("a|b"), "person", "x"), (Scope("a"), "b|person", "x")),
        ((Scope("a"), "t", "b|c"), (Scope("a|t"), "b", "c")),
        ((Scope("a%7Cb"), "t", "x"), (Scope("a|b"), "t", "x")),  # an escape already in the text stays distinct
    ],
)
def test_entity_keys_of_different_users_types_or_names_never_collide(a, b):
    assert entity_key(*a) != entity_key(*b)
    assert derived_id("entity", entity_key(*a)) != derived_id("entity", entity_key(*b))


RELATIONS = [
    ("works at", "WORKS_AT"),
    ("works-at", "WORKS_AT"),
    ("  Lives in ", "LIVES_IN"),
    ("a`b", ""),
    ("x; DROP", ""),
    ("1ST", ""),
    ("__", ""),
]


@pytest.mark.parametrize("raw, clean", RELATIONS)
def test_relation_names_are_sanitised_as_nams_sanitises_them(raw, clean):
    assert sanitise_relation(raw) == clean


def test_relation_type_uses_the_allowlist_or_falls_back():
    assert relation_type("works at", NAMS_DEFAULT_ALLOWED_RELATIONS) == ("WORKS_AT", None)
    assert relation_type("LOCATED_AT", NAMS_DEFAULT_ALLOWED_RELATIONS) == ("RELATED_TO", "located_at")
    assert relation_type("Uses `backticks`", NAMS_DEFAULT_ALLOWED_RELATIONS) == ("RELATED_TO", "uses `backticks`")
    with pytest.raises(ValueError):
        relation_type("  ", NAMS_DEFAULT_ALLOWED_RELATIONS)


def test_derived_ids_are_stable_uuids():
    assert derived_id("entity", "k") == derived_id("entity", "k") != derived_id("entity", "k2")
    assert uuid.UUID(derived_id("a", "b")).version == 5
    assert derived_id("a|b") != derived_id("a", "b")


# --- Conversation-scoped keys (ADR 0154) ----------------------------------------------------------


@pytest.mark.parametrize("conversation", ["c1", "conv|1", "50%", "a@b", "@c=nested", "%7C", "|@c=|"])
def test_a_conversation_key_round_trips_its_conversation(conversation):
    from neo4j_agent_memory.keys import conversation_key, key_parts, qualified_key

    base = entity_key(Scope("u|1"), "person", "Ana")
    key = conversation_key(base, conversation)
    assert key.count("|") == 3 and key.startswith(base + "|@c=")
    assert key_parts(key) == (base, conversation, ())
    qualified = qualified_key(key, "date_of_birth", "1990-05-02")
    assert key_parts(qualified) == (base, conversation, ("date_of_birth=1990-05-02",))


def test_key_parts_tell_a_qualifier_from_a_conversation_part():
    from neo4j_agent_memory.keys import conversation_key, key_parts, qualified_key

    base = "u1|person|sam carter"
    assert key_parts(base) == (base, None, ())
    assert key_parts(qualified_key(base, "employer", "acme")) == (base, None, ("employer=acme",))
    both = qualified_key(conversation_key(base, "conv-1"), "email", "x@c=y.example")
    assert both == "u1|person|sam carter|@c=conv-1|email=x@c=y.example"
    assert key_parts(both) == (base, "conv-1", ("email=x@c=y.example",))
    # A qualifier whose value holds '@c=' and no conversation part: the conversation is None.
    assert key_parts(qualified_key(base, "email", "x@c=y.example")) == (base, None, ("email=x@c=y.example",))
    assert key_parts(qualified_key(base, "email+date", "a|b%c")) == (base, None, ("email+date=a|b%c",))
    with pytest.raises(ValueError):
        conversation_key(base, "")


def test_public_identity_values_are_random_and_independent_of_internal_ids(monkeypatch):
    from neo4j_agent_memory import keys

    monkeypatch.setattr(keys, "new_id", lambda: "caller-id")
    for generate, prefix in ((keys.new_identifier, ""), (keys.new_origin, "store:"), (keys.new_rev, "")):
        a, b = generate(), generate()
        assert a != b and a.startswith(prefix)
        value = a.removeprefix(prefix)
        parsed = uuid.UUID(value)
        assert parsed.version == 4 and value == (parsed.hex if generate is keys.new_rev else str(parsed))
