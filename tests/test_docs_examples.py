"""Tests of the documentation's runnable examples (docs/modules/ROOT/examples/).

What `group.toml` holds and how a group runs is described in tests/support/docs_examples.py.
To record the outputs again after changing an example (all groups, or the ones named):

    uv run python tests/test_docs_examples.py --record [GROUP ...]
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from support import docs_examples
from support.docs_examples import (
    EXAMPLES,
    GROUP_FILE,
    GROUPS,
    SCRIPTED,
    TESTS,
    Group,
    compare,
    imports_models,
    load_group,
    load_groups,
    open_wiped_neo4j,
    record,
    requires_reason,
    run_group,
)


def case_ids(group: Group) -> list[tuple[str | None, str]]:
    """(provider file, test id) of each case of a group: one per provider file, or one."""
    if group.models:
        return [(model, f"{group.name}-{Path(model).stem}") for model in group.models]
    return [(None, group.name)]


def cases(backend: str, requires: bool = False) -> list:
    """One case per group of the backend, and per provider file of a model-backed group;
    the groups with `requires` (requires=True) or the others."""
    return [pytest.param(group.name, model, id=case_id)
            for group in GROUPS.values() if group.backend == backend and bool(group.requires) == requires
            for model, case_id in case_ids(group)]


REQUIRES_TEST = "test_example_group_with_requires_runs_and_prints_what_the_pages_show"


def required_passes(module: str) -> list[str]:
    """For each group whose `requires` names `module`, a regular expression matching the JUnit
    ids of its cases. An adapter's CI job (.github/scripts/run_suite.sh) requires one of each
    to pass, so the job is tied to the groups that need its adapter, not to any passing test."""
    scope = re.escape(f"tests.test_docs_examples::{REQUIRES_TEST}")
    return [scope + r"\[(?:" + "|".join(re.escape(case_id) for _, case_id in case_ids(group)) + r")\]"
            for group in GROUPS.values() if module in group.requires]


# --- What the groups hold -------------------------------------------------------------------


def test_every_python_example_is_run_or_checked():
    """A new example file is in a group's `run` or `models`, or the suite says it is not."""
    listed = set().union(*(group.files() for group in GROUPS.values()))
    found = {path.relative_to(EXAMPLES).as_posix() for path in EXAMPLES.rglob("*.py")}
    assert found == listed, f"in no group.toml: {sorted(found - listed)}; listed but missing: {sorted(listed - found)}"


def test_package_names_imported_in_documentation_examples_are_exported():
    import neo4j_agent_memory as package

    imports = {
        alias.name
        for path in EXAMPLES.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.module == "neo4j_agent_memory"
        for alias in node.names
    }
    # engine is a public submodule. The optional HTTP client stays lazy on explicit import.
    exports = set(package.__all__)
    assert "Memory" in imports
    assert imports - {"engine", "MemoryClient"} <= exports


def test_helper_modules_compile_and_every_input_file_has_its_script():
    for group in GROUPS.values():
        for helper in group.helpers:
            path = group.folder / helper
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
    for typed in EXAMPLES.rglob("*.in"):
        group = GROUPS.get(typed.parent.name)
        assert group and (typed.with_suffix(".py").name in group.scripts()
                          or typed.with_suffix(".sh").name in [step.name for step in group.run]), (
            f"{typed} is the input of no script a group runs")


def test_no_example_folder_holds_a_models_file():
    """`models.py` is the reader's copy of a provider file; in the tests a stand-in takes its place."""
    assert not sorted(EXAMPLES.rglob("models.py"))


def test_every_recorded_output_has_its_script():
    for out in EXAMPLES.rglob("*.out"):
        assert out.with_suffix(".py").exists(), f"{out} records the output of no script"


def test_scripted_output_is_marked_and_no_other_output_is():
    """SCRIPTED heads every recorded output a stand-in model produced, and no other."""
    for group in GROUPS.values():
        for script in group.scripts():
            recorded = (group.folder / script).with_suffix(".out")
            if not recorded.exists():
                continue
            scripted = bool(group.models) and imports_models(group.folder / script)
            first = recorded.read_text(encoding="utf-8").splitlines()[:1]
            assert (first == [SCRIPTED]) == scripted, f"{group.name}/{recorded.name}: the first line must be " + (
                "the scripted-output line" if scripted else "the script's own output, not the scripted-output line"
            )


# The calls whose result holds hits, and the kinds of item each can return (None: `kinds=`, or
# `search.DEFAULT_KINDS` when the call gives none).
_HIT_CALLS = {"search": None, "search_messages": ("message",), "search_facts": ("fact",),
              "search_preferences": ("preference",), "search_entities": ("entity",),
              "get_similar_traces": ("trace",), "get_precedents": ("decision",)}


def _item_classes() -> dict[str, type]:
    from neo4j_agent_memory import models
    from neo4j_agent_memory import search as _search

    classes = {kind: spec.build.__self__ for kind, spec in _search.KINDS.items()}
    return {**classes, "decision": models.Decision}


def _hit_call_kinds(call: ast.AST) -> tuple[str, ...] | None:
    """The kinds of item a call like `await memory.search(...)` can return, or None if it is no such call."""
    if isinstance(call, ast.Await):
        call = call.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in _HIT_CALLS):
        return None
    fixed = _HIT_CALLS[call.func.attr]
    if fixed is not None:
        return fixed
    from neo4j_agent_memory import search as _search

    for keyword in call.keywords:
        if keyword.arg == "kinds":
            try:
                return tuple(ast.literal_eval(keyword.value))
            except ValueError:
                return tuple(_search.KINDS)  # not a literal: any kind
    return tuple(_search.DEFAULT_KINDS)


def _narrow(test: ast.AST, hit: str, kinds: set[str], in_body: bool) -> set[str] | None:
    """The kinds a branch of `if <hit>.kind == "x"` (or `!=`, `in`, `not in`) can see; None for any other test."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and ast.unparse(test.left) == f"{hit}.kind"):
        return None
    try:
        value = ast.literal_eval(test.comparators[0])
    except ValueError:
        return None
    named = {value} if isinstance(value, str) else set(value)
    op = test.ops[0]
    if isinstance(op, (ast.NotEq, ast.NotIn)):
        in_body = not in_body
    elif not isinstance(op, (ast.Eq, ast.In)):
        return None
    return kinds & named if in_body else kinds - named


def unhandled_item_attributes(source: str) -> list[str]:
    """`hit.item.<name>` reads, in a loop over a search result's hits, that some kind of item the
    call can return does not have, unless the read sits under a test of `hit.kind` or an
    `isinstance`. Passing `hit.item` whole to a function is not checked."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    results: dict[str, tuple[str, ...]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            kinds = _hit_call_kinds(node.value)
            if kinds is not None:
                results[node.targets[0].id] = kinds
    classes = _item_classes()
    problems = []
    for loop in ast.walk(tree):
        if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and isinstance(loop.iter, ast.Attribute) and loop.iter.attr == "hits"):
            continue
        base = loop.iter.value
        kinds = results.get(base.id) if isinstance(base, ast.Name) else _hit_call_kinds(base)
        if not kinds:
            continue
        hit = loop.target.id
        for node in ast.walk(loop):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "item" and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == hit):
                continue
            possible, guarded, child, up = set(kinds), False, node, parents.get(node)
            while up is not None and up is not loop:
                if isinstance(up, (ast.If, ast.IfExp)) and child is not up.test:
                    narrowed = _narrow(up.test, hit, set(kinds), in_body=child is up.body if isinstance(up, ast.IfExp) else child in up.body)
                    if narrowed is None and ("isinstance(" in ast.unparse(up.test) or f"{hit}.kind" in ast.unparse(up.test)):
                        guarded = True  # a test this check cannot read: trust it
                    elif narrowed is not None:
                        possible &= narrowed
                child, up = up, parents.get(up)
            missing = [kind for kind in kinds if kind in possible and not hasattr(classes[kind], node.attr)]
            if missing and not guarded:
                problems.append(f"line {node.lineno}: {hit}.item.{node.attr}, which a {', '.join(missing)} hit lacks")
    return problems


def test_examples_handle_every_kind_of_item_their_searches_return():
    """A script that prints hits reads only what every kind of item its search can return has,
    or tests the kind first: a stand-in model may write fewer kinds than a real one."""
    problems = []
    for script in sorted(EXAMPLES.rglob("*.py")):
        for problem in unhandled_item_attributes(script.read_text(encoding="utf-8")):
            problems.append(f"{script.relative_to(EXAMPLES)} {problem}")
    assert not problems, "\n".join(problems)


def test_the_item_kind_check_catches_an_unhandled_kind():
    bad = ("async def f(memory, scope):\n"
           "    found = await memory.search('q', scope, kinds=['fact', 'preference'])\n"
           "    for hit in found.hits:\n        print(hit.item.text)\n")
    good = bad.replace("print(hit.item.text)",
                       "print(hit.item.preference if hit.kind == 'preference' else hit.item.text)")
    wrong_branch = bad.replace("print(hit.item.text)",
                               "print(hit.item.text if hit.kind != 'fact' else hit.item.text)")
    assert unhandled_item_attributes(bad) == ["line 4: hit.item.text, which a preference hit lacks"]
    assert unhandled_item_attributes(good) == []
    assert unhandled_item_attributes(wrong_branch) == ["line 4: hit.item.text, which a preference hit lacks"]


def test_the_scripted_distiller_writes_every_kind_of_item():
    """The default stand-in LLM gives each kind the distill stage can write, where a real model would."""
    from docs_models import distilled_items

    window = "\n".join(f"[{n}] TARGET 2026-04-02 (Thursday) user: {text}" for n, text in enumerate([
        "Our budget is $6,200.", "I always take a window seat.", "From now on answer in French.",
        "Let's book Casa do Rio."], start=1))
    assert {item["kind"] for item in distilled_items(window)} == {"fact", "preference", "instruction", "decision"}


def test_provider_files_are_not_scripts():
    for group in GROUPS.values():
        assert not set(group.scripts()) & set(group.models), group.name
        for model in group.models:
            assert not imports_models(group.folder / model), f"{group.name}/{model} imports models"


# --- Shell runner --------------------------------------------------------------------------


@pytest.mark.parametrize(("manifest", "problem"), [
    ('run = ["missing.sh"]', "not a .sh file"),
    ('run = ["run.sh", "run.sh"]', "exactly once"),
    ('run = ["run.sh"]\nnot_run = {"run.sh" = "offline"}', "exactly once"),
    ('not_run = {"run.sh" = "  "}', "nonempty reason"),
    ('not_run = {"missing.sh" = "offline"}', "not a .sh file"),
    ('run = ["run.sh"]\nserver = "other.sh"', "server"),
    ('run = ["run.sh"]\ntck_only = ["other.sh"]', "tck_only"),
    ('run = ["run.sh", "hello.py"]', "Python file is listed more than once"),
    ('run = ["hello.py"]', "shell files in no group"),
])
def test_shell_files_have_exactly_one_owner(tmp_path, manifest, problem):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "run.sh").write_text("python hello.py\n")
    (folder / "hello.py").touch()
    (folder / GROUP_FILE).write_text(manifest)
    with pytest.raises(ValueError, match=problem):
        load_groups(tmp_path)


def test_shell_only_folder_needs_a_manifest(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "install.sh").touch()
    with pytest.raises(ValueError, match="install.sh"):
        load_groups(tmp_path)
    (folder / GROUP_FILE).write_text('[not_run]\n"install.sh" = "Needs the network"\n')
    assert load_groups(tmp_path)["toy"].not_run == ("install.sh",)


def test_shell_follows_the_reader_and_records_a_wrapper_once(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / GROUP_FILE).write_text('run = ["folder.sh", "setup.py", "run.sh"]\n')
    (folder / "folder.sh").write_text(
        'mkdir ~/tutorial\ncd ~/tutorial\n'
        'echo "{repository-url} {repository-branch} {checkout-dir} ${HOME}" > attributes\n'
    )
    (folder / "setup.py").write_text('open("called", "x").close()\n')
    (folder / "run.sh").write_text("python hello.py\n")
    (folder / "hello.py").write_text(
        'from pathlib import Path\nPath("called").unlink()\nprint(input(), "2026-04-02")\n'
    )
    (folder / "hello.in").write_text("hello\n")
    (folder / "hello.out").write_text("hello 2025-01-01\n")
    group = load_group(folder / GROUP_FILE)
    outputs = run_group(group, None, tmp_path, group.reader_steps())
    attrs = yaml.safe_load((TESTS.parent / "docs/antora.yml").read_text())["asciidoc"]["attributes"]
    home = tmp_path / "home"
    assert (home / "tutorial" / "attributes").read_text().strip() == (
        f"{attrs['repository-url']} {attrs['repository-branch']} {TESTS.parent} {home}"
    )
    assert outputs == {"setup.py": "", "hello.py": "hello 2026-04-02\n"}
    compare(group, outputs)
    (folder / "hello.out").write_text("wrong\n")
    with pytest.raises(AssertionError, match="no longer prints"):
        compare(group, outputs)


@pytest.mark.parametrize("after", ["success", "failure", "timeout"])
def test_shell_stops_the_server_even_on_error(tmp_path, monkeypatch, after):
    served, server = next((group, step) for group in GROUPS.values() for step in group.run if step.server)
    folder = tmp_path / "server"
    shutil.copytree(served.folder, folder)
    steps = [*(step.name for step in served.run[:served.run.index(server) + 1]), "after.sh"]
    (folder / GROUP_FILE).write_text(f"run = {json.dumps(steps)}\nserver = {json.dumps(server.name)}\n")
    (folder / "after.sh").write_text({"success": "true", "failure": "false\ntrue", "timeout": "sleep 60"}[after])
    group = load_group(folder / GROUP_FILE)
    ready = docs_examples.ready_port
    servers = []

    def observe(server, log):
        port = ready(server, log)
        servers.append(server)
        if after == "timeout":
            monkeypatch.setattr(docs_examples, "STEP_TIMEOUT", 0.1)
        return port

    monkeypatch.setattr(docs_examples, "ready_port", observe)
    if after == "success":
        assert run_group(group, None, tmp_path, group.reader_steps()) == {}
    elif after == "failure":
        with pytest.raises(AssertionError, match="after.sh failed"):
            run_group(group, None, tmp_path, group.reader_steps())
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            run_group(group, None, tmp_path, group.reader_steps())
    assert len(servers) == 1 and servers[0].poll() is not None


# --- Running them ---------------------------------------------------------------------------


@pytest.mark.parametrize(("group", "model"), cases("relate"))
def test_example_group_runs_and_prints_what_the_pages_show(group, model, tmp_path):
    compare(GROUPS[group], run_group(GROUPS[group], model, tmp_path, GROUPS[group].reader_steps()))


TCK_GROUPS = [group.name for group in GROUPS.values() if group.tck_steps()]


# run_suite.sh matches this test's whole id, so a lone group adds no suffix to it.
@pytest.mark.parametrize("name", TCK_GROUPS, ids=[pytest.HIDDEN_PARAM] if len(TCK_GROUPS) == 1 else None)
def test_conformance_kit_shell_snippets(name, tmp_path):
    """Only the Relate TCK job runs the full suite and generates its compliance report."""
    if os.environ.get("NAM_TEST_TCK_DOCS") != "1":
        pytest.skip("runs in the Relate TCK job")
    # Reproduce the checkout layout without writing reports over a developer's files.
    shutil.copytree(TESTS.parent / "conformance", tmp_path / "conformance")
    uv = {"UV_PROJECT": str(TESTS.parent), "UV_NO_SYNC": "1", "UV_OFFLINE": "1"}
    run_group(GROUPS[name], None, tmp_path, GROUPS[name].tck_steps(), uv)


def run_if_importable(group: Group, model: str | None, cwd: Path) -> None:
    """Skip with `requires_reason` when a module the group requires is missing; else run and compare."""
    if group.missing():
        pytest.skip(requires_reason(group))
    compare(group, run_group(group, model, cwd, group.reader_steps()))


# The fallback keeps the library suite's test from becoming an empty parameter set (a skip CI
# does not accept) should no group have `requires`. It cannot satisfy an adapter's job: that job
# requires a pass of each group naming its module (required_passes), and fails when there is none.
@pytest.mark.parametrize(("group", "model"), cases("relate", requires=True) or [pytest.param(None, None, id="none")])
def test_example_group_with_requires_runs_and_prints_what_the_pages_show(group, model, tmp_path):
    """The groups that import a package the library does not install (`requires`): skipped
    here in the library suite, run by each adapter's CI job (.github/scripts/run_suite.sh)."""
    if group is not None:
        run_if_importable(GROUPS[group], model, tmp_path)


def _toy_group(folder: Path, requires: list[str]) -> Group:
    folder.mkdir()
    (folder / "hello.py").write_text("import json\nprint(json.dumps({'hello': 'Lisbon'}))\n", encoding="utf-8")
    (folder / "hello.out").write_text('{"hello": "Lisbon"}\n', encoding="utf-8")
    (folder / GROUP_FILE).write_text(f'run = ["hello.py"]\nrequires = {json.dumps(requires)}\n', encoding="utf-8")
    return load_group(folder / GROUP_FILE)


def test_a_group_whose_requirement_is_missing_skips_with_the_one_reason(tmp_path):
    group = _toy_group(tmp_path / "toy", ["json", "no_such_module_for_the_docs_tests"])
    assert group.missing() == ["no_such_module_for_the_docs_tests"]
    with pytest.raises(pytest.skip.Exception) as skipped:
        run_if_importable(group, None, tmp_path)
    assert skipped.value.msg == "needs json, no_such_module_for_the_docs_tests, which this environment cannot import"


def test_a_group_whose_requirements_are_present_runs_and_is_compared(tmp_path):
    group = _toy_group(tmp_path / "toy", ["json"])
    assert group.missing() == []
    run_if_importable(group, None, tmp_path)  # runs hello.py and compares it with hello.out
    (group.folder / "hello.out").write_text('{"hello": "Porto"}\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="no longer prints"):
        run_if_importable(group, None, tmp_path)


def test_required_passes_name_each_group_that_needs_the_module_and_nothing_else():
    assert REQUIRES_TEST == test_example_group_with_requires_runs_and_prints_what_the_pages_show.__name__
    for module in ("neo4j_agent_memory_langchain", "neo4j_agent_memory_pydantic_ai"):
        own = [group for group in GROUPS.values() if module in group.requires]
        patterns = required_passes(module)
        assert own and len(patterns) == len(own)
        for group, pattern in zip(own, patterns):
            for _, case_id in case_ids(group):
                assert re.fullmatch(pattern, f"tests.test_docs_examples::{REQUIRES_TEST}[{case_id}]")
            assert not re.fullmatch(pattern, f"tests.test_docs_examples::{REQUIRES_TEST}[none]")
    assert required_passes("no_such_module_for_the_docs_tests") == []


@pytest.mark.parametrize("requires", [[], ["neo4j_agent_memory.api"], "json"])
def test_requires_names_top_level_modules(tmp_path, requires):
    with pytest.raises(ValueError, match="requires"):
        _toy_group(tmp_path / "toy", requires)


@pytest.fixture
async def neo4j_example_database():
    """The variables a Neo4j-backed example reads, naming the wiped test database. Skips and
    fails as every Neo4j test does (conftest.open_neo4j); the name puts the tests using it
    in the Neo4j half for CI (.github/scripts/nam_ci_backends.py)."""
    return await open_wiped_neo4j()


# The fallback keeps the test from becoming an empty parameter set, a skip CI does not accept.
@pytest.mark.parametrize(("group", "model"), cases("neo4j") or [pytest.param(None, None, id="none")])
def test_neo4j_example_group_runs_and_prints_what_the_pages_show(group, model, neo4j_example_database, tmp_path):
    if group is not None:
        compare(GROUPS[group], run_group(GROUPS[group], model, tmp_path, GROUPS[group].reader_steps(),
                                         neo4j_example_database))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--required-passes"] and len(sys.argv) == 3:
        print("\n".join(required_passes(sys.argv[2])))
    elif sys.argv[1:2] == ["--record"]:
        record(sys.argv[2:])
    else:
        sys.exit("usage: test_docs_examples.py --record [GROUP ...] | --required-passes MODULE")
