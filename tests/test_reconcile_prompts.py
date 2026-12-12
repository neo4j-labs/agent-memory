"""Registration and fixed wording of reconciliation prompts."""

import pytest

from neo4j_agent_memory import ConfigError, MemoryConfig
from neo4j_agent_memory.write.reconcile import RECONCILE_V1


def test_reconcile_v2_is_a_built_in_name_and_v1_stays_the_default():
    from neo4j_agent_memory.config import RECONCILE_PROMPTS

    assert RECONCILE_PROMPTS == ("reconcile-v1", "reconcile-v2", "reconcile-v3")
    assert MemoryConfig().reconcile.prompt == "reconcile-v1"
    assert MemoryConfig().with_values({"reconcile.prompt": "reconcile-v2"}).reconcile.prompt == "reconcile-v2"
    with pytest.raises(ConfigError):
        MemoryConfig().with_values({"reconcile.prompt": "reconcile-v4"})



def test_reconcile_versions_share_opening_paragraphs_and_fixed_texts():
    import hashlib

    from neo4j_agent_memory.write.reconcile import RECONCILE_V2, RECONCILE_V3

    opening = RECONCILE_V1.split("\n\n")[:2]
    assert RECONCILE_V2.split("\n\n")[:2] == opening
    assert RECONCILE_V3.split("\n\n")[:2] == opening
    digests = {
        "reconcile-v1": (RECONCILE_V1, "df7dccdb61ca7711f8acb4d69d1ec7a72475e4fab6a2916971a4b17733560733"),
        "reconcile-v2": (RECONCILE_V2, "6a94f8c25948c09c39d3083f8af29a05bd74e307c75a24f0a6e57971c5a3246e"),
    }
    for name, (text, expected) in digests.items():
        assert hashlib.sha256(text.encode()).hexdigest() == expected, (
            f"{name}: changed text needs a new prompt name, not a new digest"
        )



def test_reconcile_v2_keeps_a_new_value_apart_from_a_contradiction():
    """A new value or a correction is a replacement and never a contradiction; a contradiction
    is a disagreement about what does not change or about one moment; a standing instruction
    is a lasting state, a one-off request is not."""
    from neo4j_agent_memory.write.reconcile import RECONCILE_V2

    assert "When the LATER statement gives a new value or corrects the EARLIER one, choose supersedes, not contradicts." in RECONCILE_V2
    assert "the LATER one neither gives a new value nor corrects the EARLIER one" in RECONCILE_V2
    assert "years of birth" not in RECONCILE_V2
    assert "A standing preference or instruction is a lasting state" in RECONCILE_V2



def test_reconcile_v3_is_a_built_in_name_and_v1_stays_the_default():
    assert MemoryConfig().reconcile.prompt == "reconcile-v1"
    assert MemoryConfig().with_values({"reconcile.prompt": "reconcile-v3"}).reconcile.prompt == "reconcile-v3"
    from neo4j_agent_memory.write.reconcile import PROMPTS, RECONCILE_V3

    assert PROMPTS["reconcile-v3"] is RECONCILE_V3



def test_reconcile_v3_changes_only_v2s_supersedes_and_contradicts_clauses():
    """Outside the two relation bullets the text is v2's; a replacement needs an
    attribute that can change; a different later account of something fixed, with no correction,
    is a contradiction; a value that can change stays a replacement."""
    from neo4j_agent_memory.write.reconcile import RECONCILE_V2, RECONCILE_V3

    def without_the_two_bullets(text: str) -> list[str]:
        return [line for line in text.split("\n") if not line.startswith(("- supersedes:", "- contradicts:"))]

    assert without_the_two_bullets(RECONCILE_V3) == without_the_two_bullets(RECONCILE_V2)
    assert "that attribute has one value at a time and can change over time" in RECONCILE_V3
    assert ("When the attribute can change and the LATER statement gives it a new value, or when the LATER "
            "statement corrects the EARLIER one, choose supersedes, not contradicts.") in RECONCILE_V3
    assert "the LATER one neither corrects the EARLIER one nor gives a new value to something that can change" in RECONCILE_V3
    assert "a different account of it said later, with no correction, is a contradiction" in RECONCILE_V3
    assert "fifteen members\" is supersedes." in RECONCILE_V3
