"""Keep the model output reference aligned with stage calls and installed providers."""

import ast
import importlib.util
import re
from pathlib import Path

import pytest
from neo4j_graphrag import llm

from neo4j_agent_memory import testing
from neo4j_agent_memory.write import criteria
from neo4j_agent_memory.write.distill import Distilled
from neo4j_agent_memory.write.summarize import Summary

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGE = (DOCS / "modules/ROOT/pages/reference/model-outputs.adoc").read_text(encoding="utf-8")
SPEC = importlib.util.spec_from_file_location("generate_model_outputs", DOCS / "tools/generate_model_outputs.py")
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)


def test_model_output_tables_are_current():
    assert "include::partial$generated/model-outputs.adoc[]" in PAGE
    assert GEN.OUT.read_text(encoding="utf-8") == GEN.render(), "Run uv run python docs/tools/generate_model_outputs.py"
    # The validator depends on n, but one set of field tables covers every n.
    for n in (0, 5):
        assert criteria.response(n).model_json_schema() == criteria.response(1).model_json_schema()


def _formats(source):
    """Follow the stage call's format argument through prompt switches and the run factory."""
    tree = ast.parse(source)
    assignments = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments.setdefault(target.id, []).append(node.value)

    def names(expr):
        if isinstance(expr, ast.IfExp):
            return names(expr.body) | names(expr.orelse)
        if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "criteria.response":
            return {criteria.response(1).__name__}
        if isinstance(expr, ast.Name) and expr.id in assignments:
            return set().union(*(names(value) for value in assignments[expr.id]))
        return {ast.unparse(expr)}

    found = set()
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        if call.func.attr == "call":
            fmt = call.args[1] if len(call.args) > 1 else next(k.value for k in call.keywords if k.arg == "output")
            found.update(names(fmt))
        elif call.func.attr == "ainvoke":
            for kw in call.keywords:
                if kw.arg == "response_format":
                    found.update(names(kw.value))
    return found


def test_every_stage_format_has_fields_and_a_call_site_on_the_page():
    # probe is constructed only by tests. llm forwards the supplied class to the provider.
    stages = ROOT / "src/neo4j_agent_memory/write"
    asked = set()
    for path in stages.rglob("*.py"):
        if path.stem not in {"probe", "llm"}:
            asked.update(_formats(path.read_text(encoding="utf-8")))
    assert asked == {model.__name__ for model in GEN.FORMATS}
    links = re.findall(r"xref:#output-([a-z0-9]+)\[`(\w+)`\]", PAGE)
    assert set(links) == {(name.lower(), name) for name in asked}


def test_an_unlisted_format_is_detected():
    source = "format_ = Summary if first else NewFormat\nrun.call(messages, format_)"
    assert _formats(source) - {model.__name__ for model in GEN.FORMATS} == {"NewFormat"}


def test_provider_lists_match_installed_classes_without_constructing_clients():
    for label, expected in (("Supported", True), ("Unsupported", False)):
        line = next(line for line in PAGE.splitlines() if line.startswith(f"* {label} by "))
        documented = set(re.findall(r"`(\w+)`", line))
        installed = {
            name for name in llm.__all__
            if name.endswith("LLM") and not name.startswith("Base")
            and getattr(llm, name).supports_structured_output is expected
        }
        assert documented == installed


async def test_guides_use_the_shipped_models_with_only_explicit_extra_replies():
    import docs_models

    assert docs_models.ScriptedEmbedder is testing.ScriptedEmbedder
    assert docs_models.scripted_embedding is testing.scripted_embedding
    default = docs_models.ScriptedLLM()
    assert isinstance(default, testing.ScriptedLLM)
    assert Distilled.model_validate_json(default.invoke("empty", response_format=Distilled).content).items == []
    for model in GEN.FORMATS:
        if model is not Distilled:
            with pytest.raises(LookupError, match=model.__name__):
                await default.ainvoke("empty", response_format=model)
    custom = docs_models.ScriptedLLM({"Distilled": lambda _: '{"items": []}', "Summary": lambda _: '{"summary": "extra"}'})
    assert custom.invoke("[1] TARGET undated user: hello", response_format=Distilled).content == '{"items": []}'
    assert (await custom.ainvoke("", response_format=Summary)).content == '{"summary": "extra"}'
