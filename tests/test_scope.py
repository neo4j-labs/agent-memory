"""The two wide scopes are distinct from every public combination of fields."""
import pytest

from neo4j_agent_memory import ConfigError, MemoryConfig, Scope, keys


def test_wide_scopes_are_created_by_name():
    own, unassigned, all_runs = Scope.agent("a"), Scope.agent(""), Scope.workspace()
    assert {own, unassigned, all_runs}.isdisjoint(
        {Scope(""), Scope("", agent_id="a"), Scope("u", agent_id="a"), Scope("", team_id="t")}
    )
    assert len({own, unassigned, all_runs, Scope.agent("a"), Scope.workspace()}) == 3
    for scope in (own, unassigned, all_runs):
        assert not scope.shared and not scope.user_id
        assert scope.conversation_id is None and scope.team_id is None
    assert unassigned.agent_id == "" and all_runs.agent_id is None
    with pytest.raises(TypeError):
        Scope("", _wide="agent")


@pytest.mark.parametrize("field", ["agent_id", "team_id"])
def test_level_ids(field):
    assert Scope("u", **{field: "x"}) != Scope("u")
    with pytest.raises(TypeError):
        Scope("u", **{field: 123})
    with pytest.raises(ValueError):
        Scope("u", **{field: ""})


def test_agent_configuration_and_entity_keys():
    assert MemoryConfig().agents.enabled is False
    with pytest.raises(ConfigError):
        MemoryConfig().with_values({"agents.enabled": "False"})
    scope = Scope("u|1", agent_id="a|1")
    for level, prefix in ((None, "u%7C1"), ("personal", "p:u%7C1"), ("agent", "a:a%7C1"), ("workspace", "w:")):
        key = keys.entity_key(scope, "PERSON", "Ada", level=level)
        assert key == f"{prefix}|person|ada"
        assert keys.key_parts(keys.conversation_key(key, "a|b")) == (key, "a|b", ())


@pytest.mark.parametrize("identifier", ["*", "x*", "*x", "x*:y"])
def test_literal_scope_ids(identifier):
    for build in (lambda: Scope(identifier), lambda: Scope("u", agent_id=identifier),
                  lambda: Scope("u", team_id=identifier), lambda: Scope.agent(identifier)):
        with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
            build()


def test_literal_scope_keeps_other_characters_and_opaque_ids():
    scope = Scope("user:V", conversation_id="run*1", agent_id="a:b", team_id="旅 行")
    assert scope.params() == dict(userId="user:V", conversationId="run*1", workspaceId=None,
                                  agentId="a:b", teamId="旅 行")
    assert Scope.agent("a:b").agent_id == "a:b"
