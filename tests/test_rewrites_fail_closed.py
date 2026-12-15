"""Target checks are library errors. Never turn a broken query into a wider read."""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from neo4j_agent_memory import Scope, _levels, _scope_filter as binding, forgetting, queries as Q
from neo4j_agent_memory._scope_filter import _rewrite, stage_space
from neo4j_agent_memory.spaces import readable
from support.query_catalog import Execution, execution, parameters, statements


def test_exact_and_minimum_counts():
    text = "MATCH (a) WHERE a.id = $id RETURN a, a.id"
    assert _rewrite(text, "a.id", "a.key", count=2).count("a.key") == 2
    assert _rewrite(text, "a.id", "a.key", at_least=1).count("a.key") == 2
    assert _rewrite(text, re.compile(r"a\.id"), "a.key", at_least=2).count("a.key") == 2
    for target, options in (("missing", {}), ("a.id", {}), ("a.id", {"at_least": 3}), ("a.id", {"count": 0})):
        with pytest.raises(RuntimeError) as error:
            _rewrite(text + " " * 100 + "tail", target, "x", **options)
        assert target in str(error.value) and text in str(error.value) and "tail" not in str(error.value)


def test_only_the_checked_helper_replaces_statement_text():
    for module in (_levels, binding, Q, forgetting):
        tree = ast.parse(Path(module.__file__).read_text())
        unchecked = {"replace", "sub", "subn"}
        if module is forgetting:
            unchecked.update({"split", "rsplit", "partition", "rpartition", "removesuffix"})
        for node in tree.body:
            if module is binding and isinstance(node, ast.FunctionDef) and node.name == "_rewrite":
                continue
            if module is forgetting and getattr(node, "name", None) != "transaction_target_queries":
                continue
            for child in ast.walk(node):
                if module is forgetting:
                    assert not isinstance(child, ast.Slice), child.lineno
                if isinstance(child, ast.Attribute):
                    assert child.attr not in unchecked, (module.__name__, child.lineno)


_TRANSACTION_DELETES = {
    "FORGET_DRAWN_USER_REFLECTIONS": ("r", None),
    "DELETE_MESSAGE_USER_REFLECTIONS_DRAWN": ("r", None),
    "DELETE_MESSAGE_CONVERSATION_REFLECTIONS_DRAWN": ("r", None),
    "DELETE_MESSAGE_OBSERVATIONS_DRAWN": ("o", None),
    "FORGET_CONVERSATION_RULES": ("s", Q.FORGET_CONVERSATION_HISTORY),
    "DELETE_MESSAGE_RULES": ("s", Q.DELETE_MESSAGE_HISTORY),
    "DELETE_MESSAGE_STATEMENTS": ("s", None),
}


@pytest.mark.parametrize("name", _TRANSACTION_DELETES)
def test_transaction_targets_are_reads(name):
    var, history = _TRANSACTION_DELETES[name]
    delete = getattr(Q, name)
    params = {"userId": "u", "conversationId": "c"}
    reads = list(forgetting.transaction_target_queries([(Q.MESSAGE_DELETE, {}), (delete, params)]))
    assert [q for q, _ in reads[:-1]] == ([history] if history else [])
    for query, values in reads:
        assert execution(query) is Execution.READ
        assert values is params
        assert isinstance(query, binding.ScopedStatement) == binding.holds_fragment(query)
    owner, _ = reads[-1]
    assert owner.endswith(f"RETURN DISTINCT {var}.identifier AS identifier, {var}.space AS space")
    assert parameters(owner) == parameters(delete)


@pytest.mark.parametrize("name", _TRANSACTION_DELETES)
async def test_changed_delete_fails_before_any_target_read(monkeypatch, name):
    delete = getattr(Q, name)
    broken = delete.replace("OPTIONAL MATCH", "OPTIONAL  MATCH")
    assert broken != delete
    monkeypatch.setattr(Q, name, broken)
    memory = SimpleNamespace(_read=AsyncMock(return_value=[]))
    with pytest.raises(RuntimeError, match="Cypher rewrite"):
        await forgetting.transaction_records(memory, [(Q.DELETE_SCOPE_STATEMENTS, {}), (broken, {})], {})
    memory._read.assert_not_awaited()


def test_changed_message_rules_fail_even_with_optimizations():
    code = """
from neo4j_agent_memory import forgetting, queries as Q
Q.DELETE_MESSAGE_RULES = Q.DELETE_MESSAGE_RULES.replace("OPTIONAL MATCH", "OPTIONAL  MATCH")
next(forgetting.transaction_target_queries([(Q.DELETE_MESSAGE_RULES, {})]))
"""
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert proc.returncode != 0 and "RuntimeError: Cypher rewrite" in proc.stderr, proc.stderr


def test_broken_import_target_fails_even_with_optimizations(tmp_path):
    package = shutil.copytree(Path(Q.__file__).parent, tmp_path / "neo4j_agent_memory",
                              ignore=shutil.ignore_patterns("__pycache__"))
    path = package / "queries.py"
    source = path.read_text()
    path.write_text(source.replace('"ON CREATE SET c.userId",', '"broken agent assignment",'))
    proc = subprocess.run([sys.executable, "-O", "-c", "import neo4j_agent_memory.queries"],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "RuntimeError:" in proc.stderr and "broken agent assignment" in proc.stderr, proc.stderr
    assert Q.MESSAGES_WRITE[:80] in proc.stderr


@pytest.mark.parametrize(("name", "target"), [
    ("STATEMENT_SOURCE_MESSAGES", " RETURN "),
    ("RECENCY_REFERENCE_SHARED", "IS NULL"),
    ("TRACE_FULLTEXT_PAGED", "hit.score AS score WHERE "),
    ("TRACE_STEPS", "(s:AgentStep) WHERE "),
    ("STATEMENT_SUPERSESSION", "[x:SUPERSEDED_BY]->(:Statement) WHERE x.closed"),
    ("SUMMARY_NODES_USER", " RETURN "),
])
async def test_broken_first_read_only_checks_agent_status(monkeypatch, name, target):
    query = getattr(Q, name)
    broken = query.replace(target, target.rstrip() + "\n" if target.endswith(" ") else target.replace(" ", "  "))
    monkeypatch.setattr(Q, name, broken)
    store = SimpleNamespace(read=AsyncMock(return_value=[]))
    forget = SimpleNamespace(excluded_users=AsyncMock(return_value=set()))
    reader = _levels.SpaceReader(store, forget, Scope("u", "c", agent_id="a"), ())
    with pytest.raises(RuntimeError, match="Cypher rewrite"):
        await reader.read(broken, {})
    store.read.assert_awaited_once_with(Q.RETIRED_AGENTS, {"agentIds": ["a"]})


def test_drift_in_predicates_and_variable_names_is_refused():
    f = _levels.filters(readable(Scope("u")), set(), None)
    for bind in (f.bind, stage_space):
        with pytest.raises(RuntimeError):
            bind(Q.MESSAGES_BY_ID.replace("m.userId = ", "m.userId= "))
        with pytest.raises(RuntimeError):
            bind("MATCH (m:Message) WHERE m.userId= $userId RETURN m")
    with pytest.raises(RuntimeError, match="userId"):
        f.bind("MATCH (m:Message), (s:Statement) WHERE m.userId = $userId AND s.userId IS  NULL RETURN m")
    with pytest.raises(RuntimeError, match="missing"):
        f.bind(Q.MESSAGES_BY_ID.replace("m.userId", "missing.userId"))
    with pytest.raises(RuntimeError):
        stage_space("MATCH (m:Message {userId:$userId}) RETURN m")


def test_stage_targets_are_required():
    with pytest.raises(RuntimeError, match="p.userId"):
        stage_space(Q.PATHS_WRITE.replace("p.space = coalesce", "p.space=coalesce"))
    with pytest.raises(RuntimeError, match="UNION ALL"):
        stage_space(Q.GdsGraph.PROJECT_USER_ANALYSIS.replace("UNION ALL", "UNION"), statements=True)


@pytest.mark.parametrize("target", [binding.USER_FRAGMENT, "{userId: $userId}", "userId = $userId"],
                         ids=["fragment", "map", "equality"])
def test_leftover_user_predicates_are_rejected(monkeypatch, target):
    def omit(text, old, new, **options):
        if options.get("count") != 0 and (old == target or
                (target == "userId = $userId" and isinstance(old, re.Pattern) and old.search("x.userId = $userId"))):
            return text
        return _rewrite(text, old, new, **options)

    monkeypatch.setattr(binding, "_rewrite", omit)
    if target == binding.USER_FRAGMENT:
        f = _levels.filters(readable(Scope("u")), set(), None)
        with pytest.raises(RuntimeError):
            f.bind(Q.MESSAGES_BY_ID)
        query = Q.MESSAGES_BY_ID
    else:
        query = Q.GdsGraph.PROJECT_USER_ANALYSIS
    with pytest.raises(RuntimeError):
        stage_space(query)


def test_conditional_rewrites_on_the_query_catalog():
    catalog = statements()

    def matching(fragment):
        return {name for name, text in catalog.items() if fragment in text}

    pages = matching("COLLECT { MATCH (s)-[r]->(x)")
    assert pages == {"DECISION_FULLTEXT_PAGED", "DECISION_VECTOR_SEARCH_USER", "DECISION_VECTOR_SEARCH_SHARED"}
    traces = matching("SEARCH rt IN (FULLTEXT INDEX")
    assert traces == {"TRACE_FULLTEXT_PAGED", "CONTEXT_TRACES_FULLTEXT_PAGED", "CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED"}
    successors = matching("[:SUPERSEDED_BY]") | matching("[x:SUPERSEDED_BY]")
    named = {name for name in successors if "->(t:Statement) WHERE x.closed" in catalog[name]}
    assert named == {f"RECONCILE_KIND_CANDIDATES{part}_{scope}" for part in ("", "_OF_IDS")
                     for scope in ("USER", "SHARED")}
    f = _levels.filters(readable(Scope("u", "c", agent_id="a")), set(), "c")
    for name in successors | pages | traces:
        text = _levels.variant(f, catalog[name], ("user:u",))
        if name in successors:
            assert ("later.space" in text) == (name not in named), name
        if name in pages:
            assert "x.space" in text and "curated: x.curated" in text, name
        if name in traces:
            assert "hit.score AS score WHERE rt.conversationId = $conversationId" in text, name
    for name in matching("SEARCH "):
        query = catalog[name]
        text = f.bind(query, ("user:u",))
        for var, label in (("s", "Statement"), ("e", "Entity")):
            if f"({var}:{label})" in query:
                field = f"conflictId: {var}.conflictId" if " AS pageSize" in query else f"{var}.conflictId AS conflictId"
                assert field in text, name
    projections = matching("gds.graph.project") & matching("Statement|Entity|Message")
    analyses = {"GdsGraph.PROJECT_USER_ANALYSIS", "GdsGraph.PROJECT_USER_ANALYSIS_FEATURES"}
    assert projections == analyses | {"Gds.PROJECT_TOPOLOGY", "GdsGraph.PROJECT_USER_GRAPH"}
    for name in projections:
        assert "Statement|Entity|Message" not in stage_space(catalog[name])
    for name in matching("{userId: $userId}") | matching("p.userId = $userId, p.space") | matching("c.userId = $userId, c.space"):
        text = stage_space(catalog[name])
        assert "userId = $userId" not in text and "{userId: $userId}" not in text, name
        assert ".space = coalesce('user:' + $userId" not in text, name
