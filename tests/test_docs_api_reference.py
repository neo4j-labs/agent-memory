"""Checks that keep the generated API reference (docs/modules/ROOT/partials/generated/api-*.adoc)
true to the code.

- The committed partials must equal what docs/tools/generate_api_reference.py writes now: a
  signature, default, field, error class or tool schema that changes in the code makes this fail
  until the partials are generated again.
- Every public object has a hand-written description, and every description names an object
  that exists; every exception the source raises is described or explained away. The generator
  enforces this; the tests below check that it does, by breaking a copy of the notes.
- What the generator finds by reading the source is checked against the running library on
  embedded Relate where that is cheap: the calls it says require a `conversation_id` refuse a
  scope without one, and each tool returns the result keys the reference lists.
- Every name the package exports is documented here or in the configuration reference.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = DOCS / "modules" / "ROOT" / "pages"


def _generator():
    spec = importlib.util.spec_from_file_location("generate_api_reference", DOCS / "tools" / "generate_api_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _generator()


# --- The partials are what the code generates ---------------------------------------------


def test_api_reference_is_what_the_code_generates():
    texts = GEN.render()
    stale = [name for name, text in texts.items()
             if not (GEN.OUT_DIR / name).exists() or (GEN.OUT_DIR / name).read_text(encoding="utf-8") != text]
    assert not stale, f"stale: {stale}: run `uv run python docs/tools/generate_api_reference.py`"
    committed = {p.name for p in GEN.OUT_DIR.glob("api-*.adoc")}
    assert committed == set(texts), f"partials no generator writes: {sorted(committed - set(texts))}"


def test_every_export_is_documented_here_or_in_the_configuration_reference():
    import neo4j_agent_memory as nam
    from neo4j_agent_memory import stores, testing, tools

    keys = {entry.key for entry in GEN.all_entries(GEN.inventory())}
    sections = tomllib.loads((DOCS / "tools" / "configuration_notes.toml").read_text(encoding="utf-8"))
    config = nam.MemoryConfig()
    config_types = {type(getattr(config, f.name)).__name__ for f in fields(config) if f.name in sections}
    documented = keys | config_types | {"MemoryConfig"}
    undocumented = [name for name in nam.__all__ if name not in documented]
    undocumented += [f"stores.{name}" for name in stores.__all__ if f"stores.{name}" not in keys]
    undocumented += [f"tools.{name}" for name in tools.__all__ if f"tools.{name}" not in keys]
    undocumented += [f"testing.{name}" for name in testing.__all__ if f"testing.{name}" not in keys]
    assert not undocumented, f"exported but missing from the API and configuration references: {undocumented}"


def test_every_public_method_of_memory_and_its_namespaces_is_documented():
    from neo4j_agent_memory import memory

    keys = {entry.key for entry in GEN.all_entries(GEN.inventory())}
    missing = []
    for cls in (memory.Memory, *GEN._namespaces().values()):
        for name in dir(cls):
            if not name.startswith("_") and callable(getattr(cls, name)) and f"{cls.__name__}.{name}" not in keys:
                missing.append(f"{cls.__name__}.{name}")
    assert not missing, missing


# --- The notes are complete and name nothing that is gone ---------------------------------


def _render_with(notes_text: str, tmp_path: Path, monkeypatch) -> str:
    """The generator's complaint about these notes, or '' when it accepts them."""
    notes = tmp_path / "notes.toml"
    notes.write_text(notes_text, encoding="utf-8")
    monkeypatch.setattr(GEN, "NOTES", notes)
    try:
        GEN.render()
    except SystemExit as error:
        return str(error)
    return ""


def _notes() -> str:
    return GEN.NOTES.read_text(encoding="utf-8")


def test_the_notes_are_accepted_as_they_stand(tmp_path, monkeypatch):
    assert _render_with(_notes(), tmp_path, monkeypatch) == ""


@pytest.mark.parametrize("change, complaint", [
    # an object with no description
    (lambda text: text.replace('["Memory.close"]\ntext = ', '["Memory.close"]\nunused = '), '["Memory.close"] has no text'),
    # a description of an object that is not in the code
    (lambda text: text + '\n["Memory.recall_everything"]\ntext = "x"\n', '["Memory.recall_everything"]: a note for an object'),
    # a parameter with no meaning
    (lambda text: text.replace('k = "Hits returned at most for each kind."\n', ""), '["Memory.search"] params.k has no meaning'),
    # a parameter that does not exist
    (lambda text: text.replace('k = "Hits returned at most for each kind."\n', 'k = "x"\ntop_k = "x"\n'), "params.top_k: no such parameter"),
    # an exception the source raises, not described
    (lambda text: text.replace('UpgradeRequiredError = "The store is at another schema version,', 'Unused = "', 1),
     '["Memory.setup"] the source raises UpgradeRequiredError'),
    # an exception described that the source does not raise
    (lambda text: text.replace('["Memory.forget".raises]\n', '["Memory.forget".raises]\nNotFoundError = "never"\n'),
     '["Memory.forget"] raises or ignore names NotFoundError'),
    # an ignored exception must also be reachable
    (lambda text: text.replace('["Memory.flush".ignore]\n', '["Memory.flush".ignore]\nQuotaError = "never"\n'),
     '["Memory.flush"] raises or ignore names QuotaError'),
    # a result field with no meaning
    (lambda text: text.replace('index = "Its place in the conversation, from 0."\n', ""), '["Message"] fields.index has no meaning'),
    # a configuration value that does not exist
    (lambda text: text.replace("#config-learn[`learn.enabled`]", "#config-learn[`learn.switched_on`]"), "`learn.switched_on`, which is not a configuration value"),
    # internal history in public text
    (lambda text: text.replace('text = "Closes the store.', 'text = "Since ADR 0080, closes the store.'), "mentions internal history"),
])
def test_the_generator_refuses_broken_notes(change, complaint, tmp_path, monkeypatch):
    broken = change(_notes())
    assert broken != _notes(), "the change did not apply: update this test"
    assert complaint in _render_with(broken, tmp_path, monkeypatch)


def test_every_note_parses_and_every_tool_has_result_keys():
    notes = tomllib.loads(_notes())
    from neo4j_agent_memory.tools import TOOL_SPECS

    for name in TOOL_SPECS:
        assert notes[f"tool:{name}"]["result_keys"], name


# --- What the generator reads from the source holds when the code runs ----------------------

# The calls whose source reaches the check that a scope has a conversation, and arguments that
# would otherwise be accepted.
NEEDS_CONVERSATION = {
    "Memory.remember": lambda m, s: m.remember(s, [{"role": "user", "content": "x"}]),
    "ShortTermMemory.add_message": lambda m, s: m.short_term.add_message(s, "user", "x"),
    "ShortTermMemory.add_messages": lambda m, s: m.short_term.add_messages(s, [{"role": "user", "content": "x"}]),
    "ShortTermMemory.get_conversation": lambda m, s: m.short_term.get_conversation(s),
    "ShortTermMemory.clear_session": lambda m, s: m.short_term.clear_session(s),
    "ReasoningMemory.start_trace": lambda m, s: m.reasoning.start_trace(s, "a task"),
}


def _tagged(text: str) -> dict[str, str]:
    """Each tag of a partial and the text inside it, nested tags included."""
    out = {}
    for match in re.finditer(r"^// tag::([^\[]+)\[\]$", text, re.M):
        end = text.index(f"// end::{match.group(1)}[]", match.end())
        out[match.group(1)] = text[match.end():end]
    return out


def test_session_table_lists_exactly_the_delegated_calls_with_their_signatures():
    from neo4j_agent_memory import session

    expected = [f"{namespace}.{method}" if namespace else method
                for namespace, methods in session.DELEGATED_CALLS.items() for method in methods]
    texts = GEN.render()
    table = _tagged(texts["api-scope.adoc"])["MemorySession"]
    links = re.findall(r"xref:reference/(\w+)\.adoc#([\w-]+)\[`session\.([\w.]+)`\]", table)
    assert sorted(call for _, _, call in links) == sorted(expected)
    for page, target, call in links:
        assert f"[#{target}]\n=== `{call.split('.')[-1]}()`" in texts[f"api-{page}.adoc"]
        assert target == GEN.anchor(*(["memory", call] if "." not in call else call.split(".")))


def test_adding_a_delegated_call_requires_a_note(monkeypatch):
    from neo4j_agent_memory import session

    calls = session.DELEGATED_CALLS
    monkeypatch.setattr(session, "DELEGATED_CALLS", {**calls, "": (*calls[""], "new_call")})
    with pytest.raises(SystemExit, match=r"MemorySession\.new_call has no feature setting note"):
        GEN.render()


def test_scope_documents_exactly_the_public_space_helpers():
    from neo4j_agent_memory import spaces

    builders = {
        "spaces.grants_org_read", "spaces.grants_user", "spaces.grants_user_agent", "spaces.grants_agent_wide",
        "spaces.grants_workspace", "spaces.grant_admin", "spaces.grants_workspace_admin", "spaces.grants_team_writer",
    }
    assert builders == {f"spaces.{name}" for name in vars(spaces) if name.startswith("grants_") or name == "grant_admin"}
    names = builders | {"spaces.check", "spaces.readable"}
    tags = _tagged(GEN.render()["api-scope.adoc"])
    assert {key for key in tags if key.startswith("spaces.")} == names
    for key in names:
        assert f"def {key.split('.')[-1]}(" in tags[key]
        assert ("*Grants.*" in tags[key]) == (key in builders)


async def test_check_can_allow_a_restricted_read_without_granting_run_text(tmp_path):
    pytest.importorskip("relate")
    from unittest.mock import patch

    from neo4j_agent_memory import Memory, Principal, SessionContext, VisibilityError, spaces
    from neo4j_agent_memory.stores import RelateStore

    async with Memory(await RelateStore.open(tmp_path / "m.rl")) as memory:
        await memory.setup()
        session = memory.session(SessionContext(
            "chat", "alice", "travel", memory.origin, Principal("travel", "agent"), spaces.grants_agent_wide("travel"),
        ))
        with patch.object(memory.store, "read") as read:
            assert spaces.check(session, "read", "user:alice") is None
            assert spaces.readable(session) == (spaces.ReadableSpace("user:alice", "numbers"),)
            read.assert_not_called()
        with pytest.raises(VisibilityError):
            spaces.check(session, "write", "user:alice")
        with pytest.raises(VisibilityError):
            await session.short_term.get_conversation()


def _requiring(fact: str) -> set[str]:
    """The members whose generated scope line states this fact."""
    found = set()
    for text in GEN.render().values():
        for key, body in _tagged(text).items():
            if fact in body and "// tag::" not in body:
                found.add(key)
    return found


def test_the_calls_said_to_require_a_conversation_are_these():
    assert _requiring("`conversation_id` is required") == set(NEEDS_CONVERSATION)


def test_the_calls_said_to_require_a_conversation_refuse_a_scope_without_one(tmp_path):
    pytest.importorskip("relate")
    from neo4j_agent_memory import Memory, Scope
    from neo4j_agent_memory.stores import RelateStore

    async def run() -> list[str]:
        memory = Memory(await RelateStore.open(tmp_path / "m.rl"))
        await memory.setup()
        accepted = []
        try:
            for key, call in NEEDS_CONVERSATION.items():
                try:
                    await call(memory, Scope("alice"))
                except ValueError as error:
                    assert "conversation_id" in str(error), (key, error)
                else:
                    accepted.append(key)
            for call in NEEDS_CONVERSATION.values():  # each is accepted with a conversation
                await call(memory, Scope("alice", conversation_id="c1"))
        finally:
            await memory.close()
        return accepted

    assert asyncio.run(run()) == []


async def test_outbox_writes_report_and_raise_read_only_error(tmp_path):
    pytest.importorskip("relate")
    from neo4j_agent_memory import Memory, MemoryConfig, ReadOnlyError
    from neo4j_agent_memory.stores import RelateStore

    config = MemoryConfig().with_values({"agents.enabled": True, "local.enabled": True, "outbox.enabled": True})
    async with Memory(await RelateStore.open(tmp_path / "m.rl"), config=config, read_only=True) as memory:
        remote = object()  # The write check precedes any contact with the remote.
        for method, arg in ((memory.outbox.push, remote), (memory.outbox.retry, ["id"]),
                            (memory.outbox.discard, ["id"]), (memory.slices.pull, remote)):
            with pytest.raises(ReadOnlyError):
                await method(arg)

    raises = GEN.Raises(GEN.SRC, namespaces=GEN._namespaces())
    for method in ("_change", "push"):
        assert "ReadOnlyError" in raises.raises(f"neo4j_agent_memory.outbox.Outbox.{method}")
    tags = _tagged(GEN.render()["api-namespaces.adoc"])
    for key in ("Outbox.push", "Outbox.retry", "Outbox.discard", "Slices.pull"):
        assert "ReadOnlyError" in tags[key]
    assert "ReadOnlyError" not in tags["Outbox.rejected"]


def test_the_calls_said_to_refuse_the_shared_scope_do(tmp_path):
    pytest.importorskip("relate")
    from neo4j_agent_memory import Memory, Scope
    from neo4j_agent_memory.stores import RelateStore

    said = _requiring("The shared scope (`user_id` `''`) is refused")
    assert said == {"RetentionMemory.archived", "RetentionMemory.reinstate", "RetentionMemory.release", "RetentionMemory.clear"}

    async def run() -> None:
        memory = Memory(await RelateStore.open(tmp_path / "m.rl"))
        await memory.setup()
        try:
            for call in (memory.retention.archived(Scope("")), memory.retention.reinstate(Scope(""), ["x"]),
                         memory.retention.release(Scope(""), ["x"]), memory.retention.clear(Scope(""))):
                with pytest.raises(ValueError, match="shared scope"):
                    await call
        finally:
            await memory.close()

    asyncio.run(run())


def test_each_tool_returns_the_result_keys_the_reference_lists(tmp_path):
    pytest.importorskip("relate")
    from neo4j_agent_memory import Memory, Scope
    from neo4j_agent_memory.stores import RelateStore
    from neo4j_agent_memory.tools import call_tool

    notes = tomllib.loads(_notes())
    scope = Scope("alice", conversation_id="trip-planning")

    async def run() -> dict[str, dict]:
        memory = Memory(await RelateStore.open(tmp_path / "m.rl"))
        await memory.setup()
        results = {}
        try:
            results["memory_remember"] = await call_tool(memory, scope, "memory_remember", {"note": "Alice prefers window seats."})
            results["memory_search"] = await call_tool(memory, scope, "memory_search", {"query": "window seats"})
            results["memory_context"] = await call_tool(memory, scope, "memory_context", {"question": "Which seat?"})
            # With no embedder, as here, the result has both keys; with one, only `context`.
            results["memory_recall_traces"] = await call_tool(memory, scope, "memory_recall_traces", {"task": "Book a seat"})
            trace = results["memory_start_trace"] = await call_tool(memory, scope, "memory_start_trace", {"task": "Book a flight"})
            step = results["memory_add_step"] = await call_tool(memory, scope, "memory_add_step", {"trace_id": trace["trace_id"]})
            results["memory_record_tool_call"] = await call_tool(
                memory, scope, "memory_record_tool_call", {"step_id": step["step_id"], "tool_name": "flight_search"})
            results["memory_complete_trace"] = await call_tool(
                memory, scope, "memory_complete_trace", {"trace_id": trace["trace_id"], "success": True})
            results["error"] = await call_tool(memory, scope, "memory_search", {"query": "x", "user": "bob"})
        finally:
            await memory.close()
        return results

    results = asyncio.run(run())
    for name, result in results.items():
        if name == "error":
            assert set(result) == {"error"} and result["error"].startswith("ValueError: ")
            continue
        assert sorted(result) == sorted(notes[f"tool:{name}"]["result_keys"]), name


# --- The pages include tags the partials have ---------------------------------------------


def test_every_included_api_tag_exists():
    texts = {name: text for name, text in GEN.render().items()}
    missing = []
    for page in PAGES.rglob("*.adoc"):
        for name, tags in re.findall(r"include::partial\$generated/(api-[a-z-]+\.adoc)\[tags?=([^\]]+)\]", page.read_text(encoding="utf-8")):
            for tag in tags.split(";"):
                tag = tag.strip().lstrip("!")
                if tag not in ("*", "**") and f"// tag::{tag}[]" not in texts.get(name, ""):
                    missing.append(f"{page.name}: {name}[tag={tag}]")
    assert not missing, missing


def test_every_generated_api_entry_is_published_once():
    """Count a class include as publishing all its nested headings and methods."""
    partials = {name: _tagged(text) for name, text in GEN.render().items()}
    counts = {(name, key): 0 for name, tags in partials.items()
              for key, body in tags.items() if "// tag::" not in body}
    include = re.compile(r"^include::partial\$generated/(api-[a-z-]+\.adoc)\[tags?=([^\]]+)\]", re.M)
    for page in (PAGES / "reference").rglob("*.adoc"):
        for name, selection in include.findall(page.read_text(encoding="utf-8")):
            tags = partials[name]
            included = set()
            for part in selection.split(";"):
                key = part.strip().lstrip("!")
                children = set(tags) if key in ("*", "**") else {key, *_tagged(tags[key])}
                if part.strip().startswith("!"):
                    included.difference_update(children)
                else:
                    included.update(children)
            for key in included:
                if (name, key) in counts:
                    counts[name, key] += 1
    wrong = {f"{name}[tag={key}]": count for (name, key), count in counts.items() if count != 1}
    assert not wrong, wrong


def test_raises_follows_an_error_raised_through_a_variable(tmp_path):
    """`raise error`, where `error` holds a caught or a constructed exception, counts as raising
    what it can hold; a call through an object the package does not define is not followed
    (docs/README.md states that limit)."""
    generator = _generator()
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "m.py").write_text(
        "def caught(run):\n"
        "    error = None\n"
        "    try:\n"
        "        run()\n"
        "    except (ScopeError, OutputError) as failure:\n"
        "        error = failure\n"
        "    raise error\n"
        "\n"
        "def built():\n"
        "    problem = StoreError('closed')\n"
        "    raise problem\n",
        encoding="utf-8")
    raises = generator.Raises(package)
    assert raises.raises("neo4j_agent_memory.m.caught") == ["OutputError", "ScopeError"]
    assert raises.raises("neo4j_agent_memory.m.built") == ["StoreError"]


def test_raises_follows_long_reverse_exception_chains_and_cycles(tmp_path):
    (tmp_path / "stage.py").write_text(
        "def execute(run):\n"
        "    a = b = c = d = e = f = None\n"
        "    for _ in range(6):\n"
        "        a = b\n"
        "        b = c\n"
        "        c: Exception = d\n"
        "        d = e\n"
        "        e = f\n"
        "        f = a\n"
        "        try: run()\n"
        "        except ScopeError as failure: f = failure\n"
        "        else: f = StoreError()\n"
        "    raise a\n"
        "def unseeded(first, second):\n"
        "    first = second\n"
        "    second = first\n"
        "    raise first\n",
        encoding="utf-8")
    raises = GEN.Raises(tmp_path)
    assert raises.raises("neo4j_agent_memory.stage.execute") == ["ScopeError", "StoreError"]
    assert raises.raises("neo4j_agent_memory.stage.unseeded") == []


@pytest.mark.parametrize("body, errors", [
    ("memory.custom.check()", ["WorkerError"]),
    ("owner = memory\nworker = owner.custom\nworker.check()", ["WorkerError"]),
    ("owner = Core()\nowner.custom.check()", ["WorkerError"]),
    ("async with Core() as active: active.custom.check()", ["WorkerError"]),
    ("check = memory.custom.check\ncheck()", ["WorkerError"]),
    ("bound = memory.session(ctx)\nworker = bound.custom\nworker.check()", ["WorkerError"]),
    ("session_alias = session\nsession_alias.custom.check()", ["WorkerError"]),
    ("other.custom.check()", []),
    ("session = other.session(ctx)\nsession.custom.check()", []),
    ("owner = Other()\nowner.custom.check()", []),
    ("owner = memory\nowner = other\nowner.custom.check()", []),
    ("worker = memory.custom\nworker = other\nworker.check()", []),
    ("if flag: memory = other\nmemory.custom.check()", []),
    ("def nested(memory): memory.custom.check()", []),
    ("[session.custom.check() for session in values]", []),
    ("Core = Other\nowner = Core()\nowner.custom.check()", []),
])
def test_raises_resolves_only_the_supplied_namespace_attributes(tmp_path, body, errors):
    from textwrap import indent

    (tmp_path / "stage.py").write_text(
        "from neo4j_agent_memory import Memory as Core\n"
        "from neo4j_agent_memory.session import MemorySession as Session\n"
        "class Worker:\n"
        "    def check(self): raise WorkerError()\n"
        "class Other: pass\n"
        "async def execute(memory: Core, session: Session, other, ctx, flag, values):\n" + indent(body, "    "),
        encoding="utf-8")
    worker = type("Worker", (), {"__module__": "neo4j_agent_memory.stage"})
    entry = "neo4j_agent_memory.stage.execute"
    assert GEN.Raises(tmp_path, namespaces={"custom": worker}).raises(entry) == errors
    assert GEN.Raises(tmp_path, namespaces={}).raises(entry) == []


def test_raises_distinguishes_memory_back_references_from_unrelated_fields(tmp_path):
    (tmp_path / "memory.py").write_text(
        "class Memory:\n"
        "    def check(self): raise MemoryError()\n"
        "    def call(self): self.custom.check()\n"
        "    def shadow(self):\n"
        "        def nested(self): self.custom.check()\n",
        encoding="utf-8")
    (tmp_path / "stage.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from .memory import Memory\n"
        "class Mixin:\n"
        "    _m: Memory\n"
        "    def mixed(self):\n"
        "        alias = self._m\n"
        "        alias.check()\n"
        "class Worker(Mixin):\n"
        "    def __init__(self, memory: 'Memory'):\n"
        "        self._m = memory\n"
        "        self.external = memory\n"
        "    def check(self): self._m.check()\n"
        "    def aliased(self):\n"
        "        first = self._m\n"
        "        second = first\n"
        "        second.check()\n"
        "    async def context(self):\n"
        "        async with self._m as active: active.check()\n"
        "    def shadowed(self, other):\n"
        "        memory = self._m\n"
        "        memory = other\n"
        "        memory.check()\n"
        "    async def supplied(self):\n"
        "        self.external.check()\n"
        "        async with self.external as active: active.check()\n"
        "class Unrelated:\n"
        "    _m: Memory\n"
        "    def check(self): self._m.check()\n"
        "class Other:\n"
        "    def __init__(self, other): self._m = other\n"
        "    def check(self): self._m.custom.check()\n",
        encoding="utf-8")
    mixin = type("Mixin", (), {"__module__": "neo4j_agent_memory.stage"})
    worker = type("Worker", (mixin,), {"__module__": "neo4j_agent_memory.stage"})
    raises = GEN.Raises(tmp_path, namespaces={"custom": worker})
    assert raises.raises("neo4j_agent_memory.memory.Memory.call") == ["MemoryError"]
    assert raises.raises("neo4j_agent_memory.memory.Memory.shadow") == []
    for method in ("Worker.aliased", "Worker.context", "Mixin.mixed"):
        assert raises.raises(f"neo4j_agent_memory.stage.{method}") == ["MemoryError"], method
    for method in ("Worker.shadowed", "Worker.supplied", "Unrelated.check", "Other.check"):
        assert raises.raises(f"neo4j_agent_memory.stage.{method}") == [], method


def test_raises_follows_a_method_on_a_locally_constructed_object(tmp_path):
    (tmp_path / "stage.py").write_text(
        "class Worker:\n"
        "    async def consider(self):\n"
        "        self.check()\n"
        "    def check(self):\n"
        "        raise StaleError()\n"
        "\n"
        "async def execute():\n"
        "    worker = Worker()\n"
        "    await worker.consider()\n"
        "\n"
        "async def external(worker):\n"
        "    await worker.consider()\n",
        encoding="utf-8")
    raises = GEN.Raises(tmp_path)
    assert raises.raises("neo4j_agent_memory.stage.execute") == ["StaleError"]
    assert raises.raises("neo4j_agent_memory.stage.external") == []


@pytest.mark.parametrize("body, errors", [
    ("worker = First()\nworker.check()\nworker = Second()", ["FirstError"]),
    ("worker = First()\nworker.check()\nworker = Second()\nworker.check()", ["FirstError", "SecondError"]),
    ("worker: First = First()\nworker.check()", ["FirstError"]),
    ("worker = First()\nworker = worker.check()\nworker.check()", ["FirstError"]),
    ("worker = First()\nworker = external\nworker.check()", []),
    ("worker = First()\nworker: Second = external\nworker.check()", []),
    ("worker = First()\nworker = factory()\nworker.check()", []),
    ("factory = First()\nworker = factory()\nworker.check()", []),
    ("def First(): return external\nworker = First()\nworker.check()", []),
    ("worker = First()\n[worker.check() for worker in values]", []),
    ("worker = First()\n[worker for worker in values]\nworker.check()", ["FirstError"]),
    ("worker = First()\ntry:\n    worker.check()\n    worker = Second()\nexcept Exception:\n    pass", ["FirstError"]),
    ("worker = First()\nmatch external:\n    case worker:\n        worker.check()", []),
    ("worker = First()\nfor value in values:\n    worker = Second()\nworker.check()", []),
    ("worker = First()\ntry:\n    worker = Second()\nexcept Exception:\n    pass\nworker.check()", []),
    ("worker = First()\nif flag:\n    worker = Second()\n    worker.check()\nworker.check()", ["SecondError"]),
    ("worker = First()\nif flag:\n    worker = external\nworker.check()", []),
    ("if flag:\n    worker = First()\nelse:\n    worker = Second()\nworker.check()", []),
    ("if flag:\n    worker = First()\nelse:\n    worker = First()\nworker.check()", ["FirstError"]),
])
def test_raises_uses_the_binding_at_each_call(tmp_path, body, errors):
    from textwrap import indent

    (tmp_path / "stage.py").write_text(
        "class First:\n"
        "    def __call__(self): return Second()\n"
        "    def check(self): raise FirstError()\n"
        "class Second:\n"
        "    def check(self): raise SecondError()\n"
        "def factory() -> First: return First()\n"
        "def execute(external, flag, values):\n" + indent(body, "    "),
        encoding="utf-8")
    assert GEN.Raises(tmp_path).raises("neo4j_agent_memory.stage.execute") == errors


def test_raises_follows_package_constructors_and_callbacks_through_cycles(tmp_path):
    (tmp_path / "workers.py").write_text(
        "class Worker:\n"
        "    def check(self, scope):\n"
        "        self.check(scope)\n"
        "        raise WorkerError()\n"
        "    def other(self): raise OtherError()\n",
        encoding="utf-8")
    (tmp_path / "stage.py").write_text(
        "from neo4j_agent_memory.workers import Worker as Imported\n"
        "import neo4j_agent_memory.workers as workers\n"
        "def execute(scope, submit):\n"
        "    first: Imported = Imported()\n"
        "    submit(first.check, scope=scope)\n"
        "    second = workers.Worker()\n"
        "    second.other()\n"
        "def relative():\n"
        "    from .workers import Worker\n"
        "    worker = Worker()\n"
        "    worker.other()\n"
        "def external(Imported):\n"
        "    worker = Imported()\n"
        "    worker.other()\n",
        encoding="utf-8")
    raises = GEN.Raises(tmp_path)
    entry = "neo4j_agent_memory.stage.execute"
    worker = "neo4j_agent_memory.workers.Worker"
    assert raises.reached(entry) == [entry, f"{worker}.check", f"{worker}.other"]
    assert raises.reached(entry, forwards_scope=True) == [entry, f"{worker}.check"]
    assert raises.raises(entry) == ["OtherError", "WorkerError"]
    assert raises.raises("neo4j_agent_memory.stage.external") == []
    assert raises.raises("neo4j_agent_memory.stage.relative") == ["OtherError"]


def test_raises_follows_the_class_yielded_by_a_package_context_manager(tmp_path):
    (tmp_path / "stage.py").write_text(
        "from contextlib import asynccontextmanager\n"
        "from typing import AsyncIterator\n"
        "class Worker:\n"
        "    def run(self): raise WorkerError()\n"
        "@asynccontextmanager\n"
        "async def prepare() -> AsyncIterator[Worker]:\n"
        "    yield Worker()\n"
        "async def execute():\n"
        "    async with prepare() as worker:\n"
        "        worker.run()\n"
        "async def shadowed(prepare):\n"
        "    worker = Worker()\n"
        "    async with prepare() as worker:\n"
        "        worker.run()\n",
        encoding="utf-8")
    raises = GEN.Raises(tmp_path)
    assert raises.raises("neo4j_agent_memory.stage.execute") == ["WorkerError"]
    assert raises.raises("neo4j_agent_memory.stage.shadowed") == []


def test_generator_refuses_an_untyped_attribute_and_an_unreadable_default():
    import inspect
    import sys

    _generator()  # puts docs/tools on the import path
    api_inventory, api_render = sys.modules["api_inventory"], sys.modules["api_render"]

    class Untyped:
        def __init__(self, value):
            self.value = value

    with pytest.raises(ValueError, match="Untyped.value"):
        api_inventory._init_attributes(Untyped)

    marker = object()
    exec_globals: dict = {"marker": marker}
    exec("def made(x=marker):\n    return x", exec_globals)  # no source file to read
    made = exec_globals["made"]
    with pytest.raises(ValueError, match="memory address"):
        api_render.default_text(made, inspect.signature(made).parameters["x"])
