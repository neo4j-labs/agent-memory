"""Checks that keep the documentation site (docs/) true to the code.

- The configuration reference is generated from the code: the committed partial must equal
  what docs/tools/generate_config_reference.py writes now, and what its Accepts column says
  each value accepts is checked against the library.
- No code or output is typed into a page: every code block is an include of an example file
  of a kind something runs or produces, every recorded output sits under the script that
  produced it, and the other ways AsciiDoc has of showing code or raw text are refused.
  Pages written to break each rule are checked to fail.
- The graph components' block macros name example files of the right kind, and a step-through
  file whose steps name scripts holds what those scripts write (docs/tools/record_steps.py).
- The sample graph that the live Cypher blocks query is exported from the running example by
  docs/tools/export_sample_graph.py: the export must load back into an empty store, and two
  exports must be the same bytes.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import re
import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODULE = DOCS / "modules" / "ROOT"
EXAMPLES = MODULE / "examples"
CONFIG_SOURCE = Path(__file__).resolve().parents[1] / "src" / "neo4j_agent_memory" / "config.py"


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, DOCS / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- The configuration reference -------------------------------------------------------------


def test_configuration_reference_is_what_the_code_generates():
    generator = _tool("generate_config_reference")
    committed = generator.OUT.read_text(encoding="utf-8")
    assert committed == generator.render(), (
        "the configuration reference is stale: run `uv run python docs/tools/generate_config_reference.py`"
    )


def test_configuration_reference_lists_every_value():
    from neo4j_agent_memory.config import MemoryConfig

    text = _tool("generate_config_reference").OUT.read_text(encoding="utf-8")
    for dotted in MemoryConfig().to_dict():
        assert f"|`{dotted}`" in text, dotted


def _rules() -> dict:
    return tomllib.loads((DOCS / "tools" / "configuration_notes.toml").read_text(encoding="utf-8"))["accepts"]


@pytest.mark.parametrize("dotted", sorted(_rules()))
def test_each_stated_rule_holds_on_both_sides(dotted):
    """Each `inside` example of a stated rule builds, and each `outside` example is refused."""
    from neo4j_agent_memory.config import MemoryConfig
    from neo4j_agent_memory.errors import ConfigError

    rule = _rules()[dotted]
    assert rule.get("inside") and rule.get("outside"), f"{dotted}: a rule needs inside and outside examples"
    for change in rule["inside"]:
        MemoryConfig().with_values(change)
    for change in rule["outside"]:
        with pytest.raises(ConfigError):
            MemoryConfig().with_values(change)


def _candidates(default, text: str) -> list:
    """Values that `text`, a value's first check, says are accepted."""
    if isinstance(default, bool) or text == "true or false":
        return [True, False]
    if text.startswith("one of "):
        return re.findall(r"'([^']*)'", text)
    names = re.findall(r"'([^']*)'", text)
    if "numbers" in text:
        return [(1.0,), (0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0), default]
    if "list" in text or "tuple" in text:
        found = [(name,) for name in names] + ([tuple(names)] if names else [])
        if "UPPER_SNAKE_CASE" in text:
            found += [("KNOWS",), ("A_B", "C"), ("RELATED_TO",)]
        if "lower-case" in text:
            found += [("x",), ("date_of_birth", "website")]
        return found + [default]
    out = [None] if "or None" in text else []
    if "integer" in text:
        low = 2 if "at least 2" in text else 1 if ("positive" in text or "from 1" in text) else 0
        high = 4 if "to 4" in text else 5 if "to 5" in text else 10**6
        return out + [v for v in (0, 1, 2, 3, 4, 5, 6, 10, 50, 51, 100, 512, 513, 10**6) if low <= v <= high]
    if "number" in text:
        values = [0.0, 0.001, 0.5, 0.78, 0.92, 0.999, 1.0, 2.0, 60.0, 400.0, 3601.0, 1e6]
        if "above 0" in text:
            values = [v for v in values if v > 0]
        if "at most 1" in text or "0 to 1" in text or "from 0 to 1" in text:
            values = [v for v in values if v <= 1]
        if "below 1" in text:
            values = [v for v in values if v < 1]
        return out + values
    return out + [default]


def test_every_value_accepts_what_its_first_check_says_unless_a_rule_is_stated():
    """The code refuses no value its first check accepts, unless the notes state the further
    rule. Catches a range, cap or cross-field rule added to the code without the reference
    saying so."""
    from neo4j_agent_memory.config import MemoryConfig
    from neo4j_agent_memory.errors import ConfigError

    generator = _tool("generate_config_reference")
    rules = _rules()
    config = MemoryConfig()
    unstated = []
    for section_field in fields(MemoryConfig):
        section = getattr(config, section_field.name)
        for f in fields(section):
            dotted = f"{section_field.name}.{f.name}"
            if dotted in rules:
                continue
            text = generator.accepted(section_field.name, section, f.name)
            for value in _candidates(getattr(section, f.name), text):
                try:
                    config.with_values({dotted: value})
                except ConfigError as error:
                    unstated.append(f"{dotted} = {value!r} is refused ({error}) though it passes '{text}'")
    assert not unstated, "state these rules in configuration_notes.toml [accepts]:\n" + "\n".join(unstated)


def _raise_texts() -> list[str]:
    """The literal text of every `raise ConfigError(...)` in config.py, `{}` for each field."""
    texts = []
    for node in ast.walk(ast.parse(CONFIG_SOURCE.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", "") == "ConfigError":
            parts = []
            for arg in node.exc.args[:1]:
                for piece in ast.walk(arg):
                    if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                        parts.append(piece.value)
                    elif isinstance(piece, ast.FormattedValue):
                        parts.append("{}")
            texts.append("".join(parts))
    return texts


def test_every_further_check_in_the_code_is_stated():
    """A raise in config.py that names a value literally and is not that value's first check
    is a further rule, which the notes must state."""
    from neo4j_agent_memory.config import MemoryConfig

    from dataclasses import replace

    from neo4j_agent_memory.errors import ConfigError

    config = MemoryConfig()
    first = {}  # each value's first check, as the full message it raises
    for section_field in fields(MemoryConfig):
        section = getattr(config, section_field.name)
        for f in fields(section):
            try:
                replace(section, **{f.name: object()})
            except ConfigError as error:
                first[f"{section_field.name}.{f.name}"] = str(error)
    rules = _rules()
    missing = []
    for text in _raise_texts():
        subject = re.match(r"^([a-z_]+\.[a-z_]+)(?: and ([a-z_]+\.[a-z_]+))?\b", text)
        named = [name for name in (subject.groups() if subject else ()) if name in first]
        bare = re.match(r"^([a-z_]+): ", text)
        if bare and bare.group(1) in {f.name for f in fields(MemoryConfig)}:
            named += [f"{bare.group(1)}.{word}" for word in re.findall(r"[a-z_]+", text) if f"{bare.group(1)}.{word}" in first]
        pattern = re.compile(".*?".join(re.escape(piece) for piece in text.split("{}")), re.S)
        for dotted in named:
            if not pattern.fullmatch(first[dotted]) and dotted not in rules:
                missing.append(f"{dotted}: {text!r}")
    assert not missing, "state these rules in configuration_notes.toml [accepts]:\n" + "\n".join(missing)


def test_curation_guide_lists_every_promotion_block():
    source = CONFIG_SOURCE.parent / "write" / "curation.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    codes = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if ast.unparse(node.func.value) not in {"blocked", "inputs['blocked']"}:
            continue
        assert node.func.attr == "append", f"check how curation writes blocked codes at line {node.lineno}"
        [value] = node.args
        if isinstance(value, ast.Name):
            # The support checks append the loop variable for each count below its minimum.
            [loop] = [n for n in ast.walk(tree) if isinstance(n, ast.For)
                      and ast.unparse(n.target) == value.id and node in ast.walk(n)]
            codes.update(ast.literal_eval(loop.iter))
        elif isinstance(value, ast.IfExp):
            codes.update((ast.literal_eval(value.body), ast.literal_eval(value.orelse)))
        else:
            codes.add(ast.literal_eval(value))

    page = MODULE / "pages" / "how-to" / "curate-organizational-memory.adoc"
    table = page.read_text(encoding="utf-8").split("[#blocked]")[1].split("|===")[1]
    assert set(re.findall(r"^\|`([a-z_]+)`$", table, re.M)) == codes


# --- No code or output typed into a page -----------------------------------------------------

# Example files whose content something runs or produces: Python and Cypher are run, a `.out`
# is a script's recorded output, and shell snippets run or have a reason in group.toml.
_KINDS = {".py", ".cypher", ".out", ".sh"}
_DELIMITERS = {"----", "....", "```", "++++", "____"}
_INCLUDE = re.compile(r"^include::example\$([^\[]+)\[[^\]]*\]$")
_BLOCK_MACRO = re.compile(r"^([a-z][a-z0-9-]*)::(\S*)\[.*\]$")
_STYLE = re.compile(r"^\[(source|listing|literal)\b[^\]]*\]$")
_CALL_IN_CODE = re.compile(r"`[^`]*\w\([^`)]+\)[^`]*`")
# The block macros a page may use: includes, images, the conditionals, and the graph components
# of docs/extensions/live-cypher, whose content is a query or a recording the build runs.
_MACROS = {"include", "image", "ifdef", "ifndef", "ifeval", "endif",
           "live-cypher", "memory-explorer", "schema-diagram", "step-through"}
# The components whose target is an example file, and the kind of file it must be.
_EXAMPLE_MACROS = {"live-cypher": ".cypher", "step-through": ".cypher"}


def page_problems(text: str, examples: Path = EXAMPLES) -> list[str]:
    """What breaks the page rules in one AsciiDoc page's text."""
    problems = []
    lines = text.splitlines()
    last_script = None  # the .py file the most recent include of a script named
    in_table = False
    previous_blank = True
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        where = f"line {i + 1}"
        if stripped == "|===":
            in_table = not in_table
        elif in_table and _CALL_IN_CODE.search(line):
            problems.append(f"{where}: code in a table cell: {stripped!r}")
        if stripped in _DELIMITERS:
            fence, start = stripped, i
            body = []
            i += 1
            while i < len(lines) and lines[i].strip() != fence:
                body.append(lines[i].strip())
                i += 1
            if fence in ("++++", "____"):
                problems.append(f"line {start + 1}: a {fence} block can show text that nothing runs")
            content = [entry for entry in body if entry]
            if fence not in ("++++", "____") and not content:
                problems.append(f"line {start + 1}: an empty block")
            for entry in content if fence not in ("++++", "____") else []:
                match = _INCLUDE.match(entry)
                if not match:
                    problems.append(f"line {start + 1}: a code block holds text, not an include of an example: {entry!r}")
                    continue
                target = match.group(1)
                path = examples / target
                if not path.exists():
                    problems.append(f"line {start + 1}: no example {target}")
                if path.suffix not in _KINDS:
                    problems.append(f"line {start + 1}: {target} is not a kind of file something runs or produces")
                if path.suffix == ".py":
                    last_script = target
                if path.suffix == ".out":
                    if not path.with_suffix(".py").exists():
                        problems.append(f"line {start + 1}: {target} records the output of no script")
                    elif last_script != str(Path(target).with_suffix(".py")):
                        problems.append(f"line {start + 1}: {target} is not under the include of the script that prints it")
            i += 1
            previous_blank = False
            continue
        if _STYLE.match(stripped):
            following = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if following not in _DELIMITERS:
                problems.append(f"{where}: {stripped} with no delimited block after it")
        macro = _BLOCK_MACRO.match(stripped)
        if macro and macro.group(1) not in _MACROS:
            problems.append(f"{where}: a block macro that is not an include: {stripped!r}")
        if macro and macro.group(1) == "include" and not line.startswith("include::partial$"):
            problems.append(f"{where}: an include outside a code block: {stripped!r}")
        if previous_blank and line[:1] in (" ", "\t") and stripped and not in_table:
            problems.append(f"{where}: an indented (literal) paragraph: {stripped!r}")
        previous_blank = not stripped
        i += 1
    return problems


def _hand_written_pages() -> list[Path]:
    generated = MODULE / "partials" / "generated"
    return sorted(p for p in [*MODULE.joinpath("pages").rglob("*.adoc"), *MODULE.joinpath("partials").rglob("*.adoc")]
                  if generated not in p.parents)


@pytest.mark.parametrize("page", _hand_written_pages(), ids=lambda p: p.relative_to(MODULE).as_posix())
def test_page_keeps_the_rules(page):
    assert page_problems(page.read_text(encoding="utf-8")) == []


_HOLES = {
    "a passthrough block": "Out:\n\n++++\n<pre>stored 99 messages</pre>\n++++\n",
    "a quote block": "____\nstored 99 messages\n____\n",
    "a literal paragraph": "Run:\n\n $ pip install something-untested\n uses typed output\n",
    "a source paragraph with no delimiters": '[source,python]\nmemory.remember(scope, "typed")\n',
    "code in a table cell": '|===\n|python typed: `await memory.forget(Scope("alice"))`\n|===\n',
    "a hand-typed text file": "[source,text]\n----\ninclude::example$first-memory/fake-output.txt[]\n----\n",
    "an output under another script": (
        "[source,python]\n----\ninclude::example$first-memory/remember.py[]\n----\n\n"
        "[source,text]\n----\ninclude::example$first-memory/search.out[]\n----\n"),
    "an output under no script": "[source,text]\n----\ninclude::example$first-memory/search.out[]\n----\n",
    "typed code in a listing": "[source,python]\n----\nprint('typed')\n----\n",
    "an unknown block macro": "video::demo.mp4[]\n",
}


@pytest.mark.parametrize("name", sorted(_HOLES))
def test_a_page_breaking_a_rule_fails(name, tmp_path):
    examples = tmp_path / "examples"
    (examples / "first-memory").mkdir(parents=True)
    for file in ("remember.py", "search.py", "search.out", "fake-output.txt"):
        (examples / "first-memory" / file).write_text("x\n", encoding="utf-8")
    assert page_problems(_HOLES[name], examples), f"{name} was not caught"


def test_a_page_keeping_the_rules_passes(tmp_path):
    examples = tmp_path / "examples"
    (examples / "first-memory").mkdir(parents=True)
    for file in ("search.py", "search.out", "run.sh"):
        (examples / "first-memory" / file).write_text("x\n", encoding="utf-8")
    page = ("= Page\n\ninclude::partial$unreleased.adoc[]\n\n[source,python]\n----\ninclude::example$first-memory/search.py[tags=**]\n----\n\n"
            "Run it:\n\n[source,shell]\n----\ninclude::example$first-memory/run.sh[]\n----\n\n"
            "[source,text]\n----\ninclude::example$first-memory/search.out[]\n----\n\n"
            "live-cypher::example$cypher/x.cypher[]\n\nmemory-explorer::[]\n\nschema-diagram::[labels=\"A,B\"]\n\n"
            "step-through::example$first-memory/steps.cypher[]\n")
    assert page_problems(page, examples) == []


def test_every_component_block_names_an_example_of_its_kind():
    for page in _hand_written_pages():
        text = page.read_text(encoding="utf-8")
        for macro, suffix in _EXAMPLE_MACROS.items():
            for target in re.findall(rf"^{macro}::example\$([^\[]+)\[", text, re.M):
                assert (EXAMPLES / target).exists(), f"{page.name}: no example {target}"
                assert target.endswith(suffix), f"{page.name}: {macro} needs a {suffix} file, not {target}"
        for target in re.findall(r"^(?:memory-explorer|schema-diagram)::(\S+)\[", text, re.M):
            assert False, f"{page.name}: memory-explorer and schema-diagram take no target, got {target!r}"


# --- Step-through files ------------------------------------------------------------------


def _step_files() -> list[Path]:
    files = []
    for page in _hand_written_pages():
        files += [EXAMPLES / t for t in re.findall(r"^step-through::example\$([^\[]+)\[", page.read_text(encoding="utf-8"), re.M)]
    return sorted(set(files))


@pytest.mark.parametrize("path", _step_files(), ids=lambda p: p.relative_to(EXAMPLES).as_posix())
def test_step_file_has_steps_that_all_name_scripts_or_none(path):
    _, markers = _tool("record_steps").parse(path.read_text(encoding="utf-8"))
    assert markers, f"{path.name}: no `// step: <caption>` line"
    named = [script for _, script in markers if script]
    assert not named or len(named) == len(markers), f"{path.name}: either every step names a script or none does"
    for script in named:
        assert (path.parent / script).exists(), f"{path.name}: no script {script} beside it"
    if named:  # the steps follow the scripts in the order the reader runs them, as group.toml gives it
        from test_docs_examples import GROUPS

        run = GROUPS[path.parent.name].scripts()
        assert set(named) <= set(run) and sorted(named, key=run.index) == named, (
            f"{path.name}: its steps name {named}, not in the order of group.toml's run = {run}")


@pytest.mark.parametrize("path", [p for p in _step_files() if p in _tool("record_steps").recorded_files()],
                         ids=lambda p: p.relative_to(EXAMPLES).as_posix())
def test_recorded_step_file_is_what_its_scripts_write(path):
    """A step file's statements are what its scripts leave in the store, times and ids aside."""
    pytest.importorskip("relate")
    recorder = _tool("record_steps")
    assert recorder.normalise(recorder.render(path)) == recorder.normalise(path.read_text(encoding="utf-8")), (
        f"{path.name} is not what its scripts write now: run `uv run python docs/tools/record_steps.py`"
    )


def test_step_recorder_finds_the_scripts_of_a_file_named_by_a_relative_path(tmp_path, monkeypatch):
    """The scripts run in a temporary directory, so a step file named relative to the current
    directory (`docs/tools/record_steps.py docs/modules/...`) must still find them beside it."""
    pytest.importorskip("relate")
    recorder = _tool("record_steps")
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "write.py").write_text(
        "import relate\n"
        "conn = relate.connect('toy.rl')\n"
        "conn.execute(\"CREATE (:Conversation {id: 'c'})\", {})\n"
        "conn.close()\n", encoding="utf-8")
    (folder / "steps.cypher").write_text("// step write.py: a conversation\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    recorded = recorder.render(Path("toy") / "steps.cypher")
    assert recorded == recorder.render(folder / "steps.cypher")
    assert "CREATE (n0:Conversation" in recorded


def test_step_recorder_writes_creations_and_changes():
    recorder = _tool("record_steps")
    before = {"nodes": {0: (("Conversation",), {"id": "c"})}, "rels": {}}
    after = {"nodes": {0: (("Conversation",), {"id": "c", "updatedAt": 2}), 1: (("Message",), {"id": "m"})},
             "rels": {0: (0, "HAS_MESSAGE", 1, {})}}
    assert recorder.statements(before, after, "t") == (
        'MATCH (n0:Conversation {id: "c"})\nCREATE (n1:Message {id: "m"}),\n       (n0)-[:HAS_MESSAGE]->(n1)\n'
        "SET n0.updatedAt = 2;")
    with pytest.raises(SystemExit):
        recorder.statements(after, before, "t")


def test_every_page_says_1_0_is_unreleased():
    for page in MODULE.joinpath("pages").rglob("*.adoc"):
        assert "include::partial$unreleased.adoc[]" in page.read_text(encoding="utf-8"), page.name


# --- The sample graph --------------------------------------------------------------------


def test_sample_graph_export_is_reproducible_and_loads_back(tmp_path):
    relate = pytest.importorskip("relate")
    exporter = _tool("export_sample_graph")
    first, second = tmp_path / "one.cypher", tmp_path / "two.cypher"
    counts = asyncio.run(exporter.export(first))
    asyncio.run(exporter.export(second))
    assert first.read_bytes() == second.read_bytes(), "two exports of the sample graph differ"
    assert not exporter._RANDOM_ID.search(first.read_text(encoding="utf-8")), "a random id is left in the export"
    assert counts["nodes"] > 20 and counts["relationships"] > 20

    conn = relate.connect(str(tmp_path / "check.rl"))
    try:
        conn.execute(first.read_text(encoding="utf-8"), {})

        def count(query: str) -> int:
            return [row.data()["n"] for row in conn.execute(query, {})][0]

        nodes = count("MATCH (n) RETURN count(n) AS n")
        rels = count("MATCH ()-[r]->() RETURN count(r) AS n")
        alice = count("MATCH (m:Message {userId: 'alice'}) RETURN count(m) AS n")
    finally:
        conn.close()
    assert (nodes, rels) == (counts["nodes"], counts["relationships"])
    assert alice == 9
