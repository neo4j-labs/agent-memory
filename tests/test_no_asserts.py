"""Runtime checks survive optimization. Constant table invariants belong here."""

import ast
from pathlib import Path
from typing import get_args

import pytest

from neo4j_agent_memory import config, engine, queries
from neo4j_agent_memory.schema.v1 import OUTCOME_VERDICTS
from neo4j_agent_memory.write import analyse, outcome, reconcile, runner, summarize


def test_no_asserts_in_src():
    root = Path(__file__).resolve().parents[1]
    offenders = [
        f"{file.relative_to(root)}:{node.lineno}"
        for file in (root / "src").rglob("*.py")
        for node in ast.walk(ast.parse(file.read_bytes(), filename=str(file)))
        if isinstance(node, ast.Assert)
    ]
    assert not offenders


@pytest.mark.parametrize(("actual", "expected"), [
    pytest.param(tuple(engine._ANALYSIS_VALUES), analyse.ORDER, id="analysis-order"),
    pytest.param(tuple(runner.STAGES), config.WRITE_STAGES, id="stage-order"),
    pytest.param(outcome.OUTCOME_V2.count(outcome._V2_RULE_5_END), 1, id="outcome-v3-replacement"),
    pytest.param(tuple(outcome.PROMPTS), config.OUTCOME_PROMPTS, id="outcome"),
    pytest.param(tuple(outcome.CONVERSATION_PROMPT), config.OUTCOME_PROMPTS, id="conversation"),
    pytest.param(set(outcome.CONVERSATION_PROMPT.values()) - set(outcome.PROMPTS), set(), id="conversation-targets"),
    pytest.param(get_args(outcome.Judged.model_fields["verdict"].annotation), OUTCOME_VERDICTS, id="verdicts"),
    pytest.param(tuple(summarize.PROMPT_SETS), config.SUMMARIZE_PROMPTS, id="summarize"),
    pytest.param(tuple(reconcile.PROMPTS), config.RECONCILE_PROMPTS, id="reconcile"),
])
def test_constant_tables(actual, expected):
    assert actual == expected


def test_property_prompt():
    from neo4j_agent_memory.write import graphrag_extract as extract

    assert extract.CORE_PROPERTIES_TEMPLATE.count(extract.PROPERTIES_RULE) == 1
    assert extract._NODE_SHAPE_PROPERTIES in extract.CORE_PROPERTIES_TEMPLATE


# Both rewrites now use the checked _rewrite helper.
@pytest.mark.parametrize("name", ["_CONTEXT_TRACES", "_LEARN_TRACES"])
def test_judged_trace_variants(name):
    assert getattr(queries, name + "_JUDGED") != getattr(queries, name)
