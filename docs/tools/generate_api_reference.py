"""Generate the API reference from the code.

    uv run python docs/tools/generate_api_reference.py          # writes the partials
    uv run python docs/tools/generate_api_reference.py --check  # exits 1 if one is stale
    uv run python docs/tools/generate_api_reference.py --audit  # counts the public objects and their docstrings

What the public API is (the line this script draws, in `inventory()`):

- the installed package version, `neo4j_agent_memory.__version__`;
- `Memory`: its constructor, the attributes its constructor sets without a leading underscore,
  and its methods without a leading underscore;
- the public functions of `neo4j_agent_memory.engine`, on the Memory page;
- the namespaces: each attribute of `Memory` that its constructor sets to an object of a class
  of `neo4j_agent_memory.namespaces` (`short_term`, `long_term`, `reasoning`, `retention`),
  and that class's methods without a leading underscore;
- `Scope` and the three value types that bind a session;
- the result types: the classes `neo4j_agent_memory` exports from `neo4j_agent_memory.models`,
  and `SchemaStatus`; their fields, properties and methods, except `from_row`, which builds a
  result from a stored row for the library's own queries;
- the errors: every exception class in `neo4j_agent_memory.errors`, exported or not;
- the stores: what `neo4j_agent_memory.stores` exports, `setup` and `migrate`, and the
  public functions of `neo4j_agent_memory.snapshot`;
- the tools: what `neo4j_agent_memory.tools` exports, and each tool's schema.

Left out, and covered elsewhere: the configuration classes (the configuration reference,
`generate_config_reference.py`), and the modules for synchronous code, framework adapters and
tracing (`sync`, `api`, `graphrag`, `tracing`), which their how-to pages document.

From the code it takes every name, signature, parameter, default, type and return type, whether
a callable is a coroutine, each result's fields, the error hierarchy, each tool's schema, the
exceptions a callable raises and the scope fields it requires. The exceptions come from the
source: the `raise` statements of the callable and of every function of the package it calls,
followed through the call graph (`Raises`). The descriptions are hand-written in
`api_reference_notes.toml`, keyed by each object's qualified name, because many docstrings in
the code are written for the project's own maintainers. The notes must describe every public
object, every parameter and field, and every exception the source raises (or say, in `ignore`,
why it cannot reach a caller); a note for an object or exception that is not there is an error.

The output is one AsciiDoc partial per reference page, `partials/generated/api-<page>.adoc`,
with a tag around each object so that a page can place prose and examples between them.
`tests/test_docs_api_reference.py` fails when a committed partial differs from what this script
writes.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple

import neo4j_agent_memory as nam
from neo4j_agent_memory import engine as nam_engine
from neo4j_agent_memory import errors as nam_errors
from neo4j_agent_memory import memory as nam_memory
from neo4j_agent_memory import models as nam_models
from neo4j_agent_memory import snapshot as nam_snapshot
from neo4j_agent_memory import stores as nam_stores
from neo4j_agent_memory import tools as nam_tools
from neo4j_agent_memory.config import MemoryConfig
from neo4j_agent_memory.namespaces import _args as nam_args
from neo4j_agent_memory import slices as nam_slices
from neo4j_agent_memory import outbox as nam_outbox

HERE = Path(__file__).resolve().parent
NOTES = HERE / "api_reference_notes.toml"
OUT_DIR = HERE.parent / "modules" / "ROOT" / "partials" / "generated"
SRC = Path(nam.__file__).resolve().parent
PAGES = ("memory", "namespaces", "scope", "results", "errors", "stores", "tools")

# Exceptions that a `raise` names but that are not errors a caller handles: a broken invariant.
NOT_CALLER_ERRORS = frozenset({"AssertionError", "NotImplementedError"})


def _is_error_name(name: str) -> bool:
    """Whether a name is an exception class's, by the package's naming."""
    return name.endswith(("Error", "Exception"))


def _caller_error(name: str) -> bool:
    """Whether an exception class raised by name is one a caller can receive."""
    return _is_error_name(name) and name not in NOT_CALLER_ERRORS


# --- Raises: the exceptions a callable's source raises, through the package's call graph ------


class _Instance(NamedTuple):
    """A receiver's class, distinct from a name bound to the constructor itself."""
    owner: str


_Bindings = dict[str, str | _Instance | None]


class Raises:
    """An index of every function and method in the package, with the `raise` statements in
    each and the calls each makes that resolve to another function of the package.

    A call resolves when it names (or is passed, to call later) a function of the same module, an imported name, an attribute
    of an imported module, a method of the same class (`self.m()`), a method on a local instance
    of a package class (`obj.m()` after `obj = Class()`), a method of `Memory` from a namespace
    (`self._m.m()`), or a namespace method (`....short_term.m()`). Calls through an
    object the package does not define (the store, the embedder, the LLM) do not resolve: what
    those raise passes through unchanged, which the pages say once rather than per call."""

    def __init__(self, root: Path) -> None:
        self.functions: dict[str, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, str | None]] = {}
        self.classes: set[str] = set()
        self.symbols: dict[str, _Bindings] = {}
        self.packages: set[str] = set()
        for path in sorted(root.rglob("*.py")):
            module = ".".join(("neo4j_agent_memory", *path.relative_to(root).with_suffix("").parts)).removesuffix(".__init__")
            if path.stem == "__init__":
                self.packages.add(module)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            table: _Bindings = {}
            self.symbols[module] = table
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self._import(module, node, table)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qualified = f"{module}.{node.name}"
                    table[node.name] = qualified
                    if isinstance(node, ast.ClassDef):
                        self.classes.add(qualified)
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                self.functions[f"{qualified}.{item.name}"] = (module, item, node.name)
                    else:
                        self.functions[qualified] = (module, node, None)

    def _import(self, module: str, node: ast.Import | ast.ImportFrom, bindings: _Bindings) -> None:
        if isinstance(node, ast.ImportFrom):
            package = module if module in self.packages else module.rpartition(".")[0]
            source = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                bindings[alias.asname or alias.name] = f"{source}.{alias.name}"
        else:
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.split(".")[0]
                bindings[alias.asname or name] = name

    def _resolve(self, module: str, cls: str | None, func: ast.expr, bindings: _Bindings) -> str | None:
        if isinstance(func, ast.Name):
            symbol = bindings.get(func.id)
            return symbol if isinstance(symbol, str) else None
        if not isinstance(func, ast.Attribute):
            return None
        value = func.value
        if isinstance(value, ast.Name) and value.id == "self" and cls:
            return f"{module}.{cls}.{func.attr}"
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id == "self" and value.attr == "_m"):
            return f"neo4j_agent_memory.memory.Memory.{func.attr}"
        if isinstance(value, ast.Attribute) and value.attr in _namespaces():
            namespace_cls = _namespaces()[value.attr]
            return f"{namespace_cls.__module__}.{namespace_cls.__name__}.{func.attr}"
        owner = bindings.get(value.id) if isinstance(value, ast.Name) else self._resolve(module, cls, value, bindings)
        if isinstance(owner, _Instance):
            owner = owner.owner
        return f"{owner}.{func.attr}" if owner else None

    def _context_class(self, target: str | None) -> str | None:
        """The yielded package class of a typed context manager used in `with ... as obj`."""
        if target is None or target not in self.functions:
            return None
        module, node, _ = self.functions[target]
        names = self.symbols[module]
        decorators = ("contextlib.contextmanager", "contextlib.asynccontextmanager")
        if (isinstance(node.returns, ast.Subscript) and isinstance(node.returns.value, ast.Name)
                and node.returns.value.id in ("Iterator", "AsyncIterator")
                and any(self._resolve(module, None, d, names) in decorators for d in node.decorator_list)):
            return self._resolve(module, None, node.returns.slice, names)
        return None

    def _join(self, bindings: _Bindings, other: _Bindings) -> None:
        """Keep only bindings that agree. A lazy module import may be absent on an unused path."""
        for name in bindings.keys() | other.keys():
            if bindings.get(name) != other.get(name):
                single = bindings.get(name, other.get(name))
                lazy = name not in bindings or name not in other
                bindings[name] = single if lazy and single in self.symbols else None

    def _callees(self, qualname: str, *, forwards_scope: bool) -> Iterator[str]:
        """Direct calls and callbacks, with the bindings in effect at each call."""
        module, node, cls = self.functions[qualname]

        def walk(item: ast.AST, bindings: _Bindings) -> Iterator[str]:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                if item is not node and not isinstance(item, ast.Lambda):
                    bindings[item.name] = None
                bindings = bindings.copy()
            elif isinstance(item, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                local = bindings.copy()
                for generator in item.generators:
                    yield from walk(generator.iter, local)
                    yield from walk(generator.target, local)
                    for condition in generator.ifs:
                        yield from walk(condition, local)
                for expr in (item.key, item.value) if isinstance(item, ast.DictComp) else (item.elt,):
                    yield from walk(expr, local)
                return
            elif isinstance(item, ast.arg):
                bindings[item.arg] = None
            elif isinstance(item, (ast.Import, ast.ImportFrom)):
                self._import(module, item, bindings)
            elif isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
                bindings[item.id] = None
            elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.withitem)):
                if isinstance(item, ast.withitem):
                    value = item.context_expr
                    targets = [item.optional_vars] if item.optional_vars else []
                else:
                    value = item.value
                    targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                if value is None:  # An annotation alone does not assign.
                    return
                yield from walk(value, bindings)
                constructor = self._resolve(module, cls, value.func, bindings) if isinstance(value, ast.Call) else None
                if isinstance(item, ast.withitem):
                    constructor = self._context_class(constructor)
                for target in targets:
                    yield from walk(target, bindings)
                    if isinstance(target, ast.Name) and constructor is not None and constructor in self.classes:
                        bindings[target.id] = _Instance(constructor)
                return
            elif isinstance(item, ast.If):
                yield from walk(item.test, bindings)
                other = bindings.copy()
                for stmt in item.body:
                    yield from walk(stmt, bindings)
                for stmt in item.orelse:
                    yield from walk(stmt, other)
                self._join(bindings, other)
                return
            elif isinstance(item, (ast.Try, ast.TryStar)):
                # A handler may run after any prefix of the try block.
                interrupted = bindings.copy()
                for stmt in item.body:
                    yield from walk(stmt, bindings)
                    self._join(interrupted, bindings)
                for stmt in item.orelse:
                    yield from walk(stmt, bindings)
                for handler in item.handlers:
                    caught = interrupted.copy()
                    if handler.name:
                        caught[handler.name] = None
                    yield from walk(handler, caught)
                    self._join(bindings, caught)
                for stmt in item.finalbody:
                    yield from walk(stmt, bindings)
                return
            elif isinstance(item, (ast.For, ast.AsyncFor, ast.While, ast.Match)):
                # A loop may never run or run again. A match may select no case.
                for write in ast.walk(item):
                    if isinstance(write, ast.Name) and isinstance(write.ctx, (ast.Store, ast.Del)):
                        bindings[write.id] = None
                    elif isinstance(write, (ast.MatchAs, ast.MatchStar)) and write.name:
                        bindings[write.name] = None
                bindings = bindings.copy()
            elif isinstance(item, ast.match_case):
                bindings = bindings.copy()
            elif isinstance(item, ast.Call):
                # Only a helper receiving the caller's scope can impose a conversation requirement.
                args = [*item.args, *(keyword.value for keyword in item.keywords)]
                if not forwards_scope or any(isinstance(arg, ast.Name) and arg.id == "scope" for arg in args):
                    # Include callbacks such as `asyncio.to_thread(_copy, ...)`.
                    for candidate in (item.func, *item.args):
                        target = self._resolve(module, cls, candidate, bindings)
                        if target is not None and target in self.functions:
                            yield target
            for child in ast.iter_child_nodes(item):
                yield from walk(child, bindings)

        yield from walk(node, self.symbols[module])

    @staticmethod
    def _bound(node: ast.AST) -> dict[str, set[str]]:
        """For each variable of the function that holds a caught or constructed exception, the
        exception classes it can hold: `except (A, B) as e`, `e = A(...)`, and `e = other`
        where `other` is one of those, so that `raise e` counts as raising them."""
        def names(expr: ast.AST | None) -> set[str]:
            items = expr.elts if isinstance(expr, ast.Tuple) else [expr] if expr is not None else []
            out = set()
            for item in items:
                target = item.func if isinstance(item, ast.Call) else item
                name = target.id if isinstance(target, ast.Name) else target.attr if isinstance(target, ast.Attribute) else ""
                if _is_error_name(name):
                    out.add(name)
            return out
        bound: dict[str, set[str]] = {}
        for item in ast.walk(node):
            if isinstance(item, ast.ExceptHandler) and item.name:
                bound.setdefault(item.name, set()).update(names(item.type))
        for _ in range(3):  # follow `e = other` a few steps
            for item in ast.walk(node):
                if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
                    targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                    found = names(item.value) if isinstance(item.value, ast.Call) else (
                        bound.get(item.value.id, set()) if isinstance(item.value, ast.Name) else set())
                    for target in targets:
                        if isinstance(target, ast.Name) and found:
                            bound.setdefault(target.id, set()).update(found)
        return bound

    @classmethod
    def _direct(cls, node: ast.AST) -> list[str]:
        found = []
        bound = None
        for item in ast.walk(node):
            if isinstance(item, ast.Raise) and item.exc is not None:
                exc = item.exc.func if isinstance(item.exc, ast.Call) else item.exc
                name = exc.id if isinstance(exc, ast.Name) else exc.attr if isinstance(exc, ast.Attribute) else ""
                if _caller_error(name):
                    found.append(name)
                elif isinstance(exc, ast.Name):  # `raise error`: what the variable can hold
                    bound = cls._bound(node) if bound is None else bound
                    found += [n for n in sorted(bound.get(exc.id, ())) if n not in NOT_CALLER_ERRORS]
        return found

    def reached(self, qualname: str, *, forwards_scope: bool = False) -> list[str]:
        """Every function of the package `qualname` reaches, itself first, in call order."""
        seen: dict[str, None] = {}
        stack = [qualname]
        while stack:
            current = stack.pop(0)
            if current in seen or current not in self.functions:
                continue
            seen[current] = None
            stack.extend(self._callees(current, forwards_scope=forwards_scope))
        return list(seen)

    def raises(self, qualname: str) -> list[str]:
        """The exception classes the source raises in `qualname` or what it reaches, sorted."""
        found: set[str] = set()
        for name in self.reached(qualname):
            found.update(self._direct(self.functions[name][1]))
        return sorted(found)

    def refuses_conversation(self, qualname: str) -> bool:
        """The callable raises when its scope has a conversation_id."""
        node = self.functions[qualname][1]
        for item in ast.walk(node):
            if (isinstance(item, ast.If) and isinstance(item.test, ast.Compare)
                    and ast.unparse(item.test) == "scope.conversation_id is not None"
                    and any(isinstance(statement, ast.Raise) for statement in item.body)):
                return True
        return False


# --- The inventory ------------------------------------------------------------------------


class Entry:
    """One documented object. A plain class, not a dataclass, so the script also loads
    when a test imports it from its path without registering it as a module."""

    def __init__(self, key: str, kind: str, page: str, anchor: str, obj: Any = None, parent: str | None = None,
                 title: str = "", access: str = "", export_module: str | None = None) -> None:
        self.key = key  # the qualified name, and the key of its note
        self.kind = kind  # class, constructor, method, function, property, field, attribute, constant, tool
        self.page = page
        self.anchor = anchor
        self.obj = obj
        self.parent = parent
        self.title = title
        self.access = access  # how a reader reaches it, such as `memory.short_term`
        self.export_module = export_module
        self.members: list[Entry] = []


def anchor(*parts: str) -> str:
    return "api-" + "-".join(re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-") for part in parts)


def _source_order(cls: type) -> list[str]:
    """The names a class body defines, in the order it defines them."""
    return list(cls.__dict__)


def _public_methods(cls: type, *, inherited: bool = False) -> Iterator[tuple[str, Any]]:
    classes = (cls, *(owner for owner in cls.__mro__[1:] if inherited and dataclasses.is_dataclass(owner)))
    for name in dict.fromkeys(name for owner in classes for name in _source_order(owner)):
        if name.startswith("_"):
            continue
        member = inspect.getattr_static(cls, name)
        if name == "from_row":
            continue
        if isinstance(member, (staticmethod, classmethod)) or inspect.isfunction(member):
            yield name, member
        elif isinstance(member, property):
            yield name, member


def _init_attributes(cls: type) -> list[tuple[str, str]]:
    """(name, type) of each attribute without a leading underscore that the class's own
    `__init__` sets, in order; the type is the annotation of the parameter of the same name,
    or the class the attribute is built from."""
    init = cls.__dict__.get("__init__")
    if init is None:
        return []
    tree = ast.parse(_dedent(inspect.getsource(init)))
    annotations = {name: str(param.annotation) for name, param in inspect.signature(init).parameters.items()}
    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and not target.attr.startswith("_")
                        and target.attr not in dict(out)):
                    value = node.value.orelse if isinstance(node.value, ast.IfExp) else node.value
                    if isinstance(node, ast.AnnAssign):
                        kind = ast.unparse(node.annotation)
                    elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id[:1].isupper():
                        kind = value.func.id
                    else:
                        kind = annotations.get(target.attr, "")
                    out.append((target.attr, kind.replace("'", "")))
    return out


def _dedent(source: str) -> str:
    lines = source.splitlines()
    indent = min(len(line) - len(line.lstrip()) for line in lines if line.strip())
    return "\n".join(line[indent:] for line in lines)


@functools.cache
def _namespaces() -> dict[str, type]:
    """Each attribute of Memory set to an object of a class of neo4j_agent_memory.namespaces
    (`short_term`, ...), with its class: the one source of the namespaces for the call graph and
    the inventory."""
    out = {}
    for attribute, kind in _init_attributes(nam.Memory):
        cls = getattr(nam_memory, kind, None)
        if isinstance(cls, type) and cls.__module__.startswith("neo4j_agent_memory.namespaces."):
            out[attribute] = cls
    # Agent features are lazy properties. Their import targets name the same classes
    # without having to create a memory, open a store or enable a write stage.
    for attribute, member in _public_methods(nam.Memory):
        if not isinstance(member, property) or member.fget is None:
            continue
        tree = ast.parse(_dedent(inspect.getsource(member.fget)))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("neo4j_agent_memory.namespaces."):
                for alias in node.names:
                    if alias.name.endswith("Memory"):
                        out[attribute] = getattr(importlib.import_module(node.module), alias.name)
    out["slices"] = nam_slices.Slices
    out["outbox"] = nam_outbox.Outbox
    return out


def inventory() -> dict[str, list[Entry]]:
    pages: dict[str, list[Entry]] = {page: [] for page in PAGES}

    pages["memory"].append(Entry("__version__", "constant", "memory", anchor("version"), nam.__version__,
                                 title="__version__", access="neo4j_agent_memory"))

    # memory: the Memory class, its constructor, attributes and verbs.
    memory = Entry("Memory", "class", "memory", anchor("memory"), nam.Memory, title="Memory")
    memory.members.append(Entry("Memory.__init__", "constructor", "memory", anchor("memory", "constructor"),
                                nam.Memory, "Memory", "Memory()", access="Memory"))
    for name, kind in _init_attributes(nam.Memory):
        memory.members.append(Entry(f"Memory.{name}", "attribute", "memory", anchor("memory", name),
                                    kind, "Memory", name))
    for name, member in _public_methods(nam.Memory):
        if isinstance(member, property) and name in _namespaces():
            memory.members.append(Entry(f"Memory.{name}", "attribute", "memory", anchor("memory", name),
                                        _namespaces()[name].__name__, "Memory", name))
            continue
        memory.members.append(Entry(f"Memory.{name}", "method", "memory", anchor("memory", name),
                                    getattr(nam.Memory, name), "Memory", f"{name}()", access="memory"))
    pages["memory"].append(memory)

    # engine: the public single-stage entries, reached by their module rather than as Memory methods.
    for name, obj in vars(nam_engine).items():
        if name.startswith("_") or not inspect.isfunction(obj) or obj.__module__ != nam_engine.__name__:
            continue
        key = f"engine.{name}"
        pages["memory"].append(Entry(key, "function", "memory", anchor(name), obj, title=f"{name}()",
                                     access="neo4j_agent_memory.engine"))

    # namespaces: each attribute of Memory set to an object of a class of neo4j_agent_memory.namespaces.
    for attribute, cls in _namespaces().items():
        kind = cls.__name__
        namespace = Entry(kind, "class", "namespaces", anchor(attribute), cls, title=f"memory.{attribute}",
                          access=f"memory.{attribute}")
        # A namespace may split a set of related methods into a mixin, such
        # as the statistics on runs. Keep the public namespace as their owner.
        seen = set()
        for base in cls.__mro__:
            for name, member in _public_methods(base):
                if name in seen:
                    continue
                seen.add(name)
                namespace.members.append(Entry(f"{kind}.{name}", "method", "namespaces", anchor(attribute, name),
                                               getattr(cls, name), kind, f"{name}()", access=f"memory.{attribute}"))
        pages["namespaces"].append(namespace)

    # scope and sessions
    for cls in (nam.Scope, nam.Principal, nam.Grant, nam.SessionContext):
        name = cls.__name__
        entry = Entry(name, "class", "scope", anchor(name), cls, title=name, access=name)
        _add_dataclass_members(entry, cls, "scope")
        pages["scope"].append(entry)

    # results: what the package exports from models, in the order models defines them, and SchemaStatus.
    exported = set(nam.__all__)
    result_classes = [(cls, nam.__name__) for name, cls in vars(nam_models).items()
                      if isinstance(cls, type) and cls.__module__ == nam_models.__name__ and name in exported]
    result_classes.append((nam.SchemaStatus, nam.__name__))
    for module, names in ((nam_slices, ("SliceBudget", "SliceInfo")), (nam_outbox, ("JournalEntry", "PushReport"))):
        result_classes.extend((getattr(module, name), module.__name__) for name in names)
    for cls, module in result_classes:
        entry = Entry(cls.__name__, "class", "results", anchor(cls.__name__), cls,
                      title=cls.__name__, export_module=module)
        _add_dataclass_members(entry, cls, "results")
        pages["results"].append(entry)

    # errors: every exception class of the errors module, in the order it defines them.
    for name, cls in vars(nam_errors).items():
        if isinstance(cls, type) and issubclass(cls, BaseException) and cls.__module__ == nam_errors.__name__:
            key = name if name in exported else f"errors.{name}"
            entry = Entry(key, "class", "errors", anchor(name), cls, title=name)
            for attribute, kind in _init_attributes(cls):
                entry.members.append(Entry(f"{key}.{attribute}", "attribute", "errors", anchor(name, attribute),
                                           kind, key, attribute))
            pages["errors"].append(entry)

    # stores: what neo4j_agent_memory.stores exports, setup and migrate, and the snapshot functions.
    for name in nam_stores.__all__:
        obj = getattr(nam_stores, name)
        key = f"stores.{name}"
        if isinstance(obj, type):
            entry = Entry(key, "class", "stores", anchor(name), obj, title=name, access=name)
            if "__init__" in obj.__dict__ and not getattr(obj, "_is_protocol", False):
                entry.members.append(Entry(f"{key}.__init__", "constructor", "stores", anchor(name, "constructor"),
                                           obj, key, f"{name}()", access=name))
            for member_name, member in _public_methods(obj):
                kind = "property" if isinstance(member, property) else "method"
                entry.members.append(Entry(f"{key}.{member_name}", kind, "stores", anchor(name, member_name),
                                           getattr(obj, member_name), key,
                                           member_name if kind == "property" else f"{member_name}()", access=name))
        else:
            entry = Entry(key, "function", "stores", anchor(name), obj, title=f"{name}()",
                          access="neo4j_agent_memory.stores")
        pages["stores"].append(entry)
    for name in ("setup", "migrate"):
        pages["stores"].append(Entry(name, "function", "stores", anchor(name), getattr(nam, name),
                                     title=f"{name}()", access="neo4j_agent_memory"))
    for name, obj in vars(nam_snapshot).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != nam_snapshot.__name__:
            continue
        key = f"snapshot.{name}"
        if isinstance(obj, type):
            entry = Entry(key, "class", "stores", anchor(name), obj, title=name, access="neo4j_agent_memory.snapshot")
            _add_dataclass_members(entry, obj, "stores")
        else:
            entry = Entry(key, "function", "stores", anchor(name), obj, title=f"{name}()",
                          access="neo4j_agent_memory.snapshot")
        pages["stores"].append(entry)

    # tools: the module's exports, then one entry per tool.
    for name in nam_tools.__all__:
        obj = getattr(nam_tools, name)
        key = f"tools.{name}"
        if callable(obj) and not isinstance(obj, type):
            pages["tools"].append(Entry(key, "function", "tools", anchor(name), obj, title=f"{name}()",
                                        access="neo4j_agent_memory.tools"))
        else:
            pages["tools"].append(Entry(key, "constant", "tools", anchor("constant", name), obj, title=name,
                                        access="neo4j_agent_memory.tools"))
    for name, spec in nam_tools.TOOL_SPECS.items():
        pages["tools"].append(Entry(f"tool:{name}", "tool", "tools", anchor("tool", name), spec, title=name))
    return pages


def _add_dataclass_members(entry: Entry, cls: type, page: str) -> None:
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if not f.init and f.name.startswith("_"):
                continue
            entry.members.append(Entry(f"{entry.key}.{f.name}", "field", page, anchor(cls.__name__, f.name), f,
                                       entry.key, f.name))
    for name, member in _public_methods(cls, inherited=True):
        kind = "property" if isinstance(member, property) else "method"
        entry.members.append(Entry(f"{entry.key}.{name}", kind, page, anchor(cls.__name__, name),
                                   getattr(cls, name) if kind == "method" else member, entry.key,
                                   name if kind == "property" else f"{name}()", access=cls.__name__))


def all_entries(pages: dict[str, list[Entry]]) -> Iterator[Entry]:
    for entries in pages.values():
        for entry in entries:
            yield entry
            yield from entry.members


def callable_of(entry: Entry) -> Callable[..., Any] | None:
    """The function whose signature and source document the entry, or None."""
    if entry.kind == "constructor":
        return entry.obj.__dict__["__init__"]
    if entry.kind in ("method", "function"):
        return inspect.unwrap(entry.obj)
    if entry.kind == "class" and dataclasses.is_dataclass(entry.obj) and "__post_init__" in entry.obj.__dict__:
        return entry.obj.__post_init__
    return None


def source_name(func: Callable[..., Any]) -> str:
    return f"{func.__module__}.{func.__qualname__}"


# --- Rendering ------------------------------------------------------------------------------


def code(text: str) -> str:
    """Monospace with no inline substitutions, safe in a table cell."""
    return "`+" + text.replace("|", "\\|") + "+`"


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def annotation(value: Any) -> str:
    if value is inspect.Parameter.empty or value is inspect.Signature.empty:
        return ""
    return (value if isinstance(value, str) else getattr(value, "__name__", repr(value))).replace("'", "")


def _default_sources(func: Callable[..., Any]) -> dict[str, str]:
    """Each parameter's default as the source writes it, such as `MIGRATIONS`."""
    try:
        tree = ast.parse(_dedent(inspect.getsource(func)))
    except (OSError, TypeError):
        return {}
    node = tree.body[0]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    out = {arg.arg: ast.unparse(default) for arg, default in zip(positional[len(positional) - len(args.defaults):], args.defaults)}
    out.update({arg.arg: ast.unparse(default) for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is not None})
    return out


def default_text(func: Callable[..., Any], param: inspect.Parameter) -> str:
    """The default's value, or the name the source gives it when the value is long."""
    text = repr(param.default)
    if len(text) > 60 or " at 0x" in text:
        return _default_sources(func).get(param.name, text)
    return text


def signature_line(entry: Entry, func: Callable[..., Any]) -> str:
    sig = inspect.signature(func)
    parts: list[str] = []
    star = False
    for param in sig.parameters.values():
        if param.name in ("self", "cls"):
            continue
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        name = {inspect.Parameter.VAR_KEYWORD: "**", inspect.Parameter.VAR_POSITIONAL: "*"}.get(param.kind, "") + param.name
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            star = True
        text = name
        hint = annotation(param.annotation)
        if hint:
            text += f": {hint}"
        if param.default is not inspect.Parameter.empty:
            text += (" = " if hint else "=") + default_text(func, param)
        parts.append(text)
    returns = annotation(sig.return_annotation)
    prefix = "async def " if inspect.iscoroutinefunction(func) else "def "
    if entry.kind == "constructor":
        name, prefix, returns = entry.access, "", ""
    elif entry.kind == "method":
        name = f"{entry.access}.{entry.key.split('.')[-1]}" if entry.access else entry.key.split(".")[-1]
        member = inspect.getattr_static(_owner(entry), entry.key.split(".")[-1])
        if isinstance(member, classmethod):
            prefix = "@classmethod\n" + prefix
    else:
        name = entry.key.split(".")[-1]
    tail = f" -> {returns}" if returns else ""
    one_line = f"{prefix}{name}({', '.join(parts)}){tail}"
    if len(one_line.split("\n")[-1]) <= 88 or not parts:
        return one_line
    return f"{prefix}{name}(\n" + "".join(f"    {part},\n" for part in parts) + f"){tail}"


def _owner(entry: Entry) -> type:
    func = entry.obj
    module = sys.modules[func.__module__]
    owner: Any = module
    for part in func.__qualname__.split(".")[:-1]:
        owner = getattr(owner, part)
    return owner


class Renderer:
    def __init__(self, notes: dict[str, Any], raises: Raises) -> None:
        self.notes = notes
        self.raises = raises
        self.problems: list[str] = []
        self.used: set[str] = set()
        self.raised_by_calls: dict[str, list[Entry]] = {}  # exception name -> the entries that raise it

    def note(self, key: str) -> dict[str, Any]:
        self.used.add(key)
        if key not in self.notes:
            self.problems.append(f"[\"{key}\"] has no note")
            return {}
        return self.notes[key]

    def text(self, key: str, note: dict[str, Any], name: str = "text") -> str:
        value = note.get(name)
        if not value:
            self.problems.append(f"[\"{key}\"] has no {name}")
            return ""
        return value.strip()

    # one page

    def page(self, page: str, entries: list[Entry]) -> str:
        out = ["// Generated by docs/tools/generate_api_reference.py from src/neo4j_agent_memory/",
               "// and docs/tools/api_reference_notes.toml. Do not edit: change those and run the script.", ""]
        if page == "errors":
            out += ["// tag::hierarchy[]", *self.hierarchy(entries), "// end::hierarchy[]", ""]
        for entry in entries:
            out += [f"// tag::{entry.key}[]", *self.entry(entry), f"// end::{entry.key}[]", ""]
        while out and not out[-1]:
            out.pop()
        return "\n".join(out) + "\n"

    def entry(self, entry: Entry) -> list[str]:
        if entry.kind == "class":
            return self.cls(entry)
        if entry.kind in ("function",):
            return self.function(entry, "==")
        if entry.kind == "constant":
            return self.constant(entry)
        if entry.kind == "tool":
            return self.tool(entry)
        raise AssertionError(entry.kind)

    def cls(self, entry: Entry) -> list[str]:
        """A class: its head (tag `<key>.head`), constructor, attributes (tag `<key>.attributes`),
        then each method and property, each in a tag named by its key."""
        note = self.note(entry.key)
        out = [f"// tag::{entry.key}.head[]", f"[#{entry.anchor}]", f"== `{entry.title}`", ""]
        cls = entry.obj
        if entry.page == "errors":
            out += self.error_head(entry, note)
        elif entry.page == "namespaces":
            out += [f"Class `{cls.__name__}`, reached as `{entry.access}`.", ""]
        elif dataclasses.is_dataclass(cls):
            frozen = cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
            out += [f"`{cls.__name__}`, from `{_import_path(entry)}`: a {'frozen ' if frozen else ''}dataclass.", ""]
        else:
            out += [f"`{cls.__name__}`, from `{_import_path(entry)}`.", ""]
        out += [self.text(entry.key, note), ""]
        if entry.page == "errors":
            out += self.raised_by(entry)
        fields_ = [m for m in entry.members if m.kind == "field"]
        if fields_:
            out += self.fields(entry, fields_)
        if entry.page == "scope":
            out += self.constructor_raises(entry)
        attributes = [m for m in entry.members if m.kind == "attribute"]
        if entry.page == "errors" and attributes:
            out += self.attributes(entry, attributes)
            attributes = []
        out += [f"// end::{entry.key}.head[]", ""]
        for member in entry.members:
            if member.kind == "constructor":
                out += [f"// tag::{member.key}[]", *self.function(member, "==="), f"// end::{member.key}[]", ""]
        if attributes:
            out += [f"// tag::{entry.key}.attributes[]", *self.attributes(entry, attributes),
                    f"// end::{entry.key}.attributes[]", ""]
        for member in entry.members:
            if member.kind in ("method", "property"):
                body = self.function(member, "===") if member.kind == "method" else self.prop(member)
                out += [f"// tag::{member.key}[]", *body, f"// end::{member.key}[]", ""]
        while out and not out[-1]:
            out.pop()
        return out

    def error_head(self, entry: Entry, note: dict[str, Any]) -> list[str]:
        cls = entry.obj
        bases = ", ".join(f"`{base.__name__}`" for base in cls.__bases__)
        exported = "from `neo4j_agent_memory`" if not entry.key.startswith("errors.") else \
            "from `neo4j_agent_memory.errors` (not exported by the package)"
        return [f"`{cls.__name__}`, {exported}. Subclass of {bases}.", ""]

    def constructor_raises(self, entry: Entry) -> list[str]:
        func = callable_of(entry)
        if func is None:
            return []
        return self.raise_table(entry.key, self.note(entry.key), func, entry)

    def fields(self, entry: Entry, members: list[Entry]) -> list[str]:
        with_default = entry.page in ("scope",)
        out = [f".Fields of `{entry.title}`"]
        if with_default:
            out += ['[cols="2,3,2,6",options="header"]', "|===", "|Field |Type |Default |Meaning", ""]
        else:
            out += ['[cols="2,3,7",options="header"]', "|===", "|Field |Type |Meaning", ""]
        meanings = self.note(entry.key).get("fields", {})
        names = [m.title for m in members]
        for extra in sorted(set(meanings) - set(names)):
            self.problems.append(f"[\"{entry.key}\"] fields.{extra}: no such field")
        for member in members:
            f = member.obj
            meaning = meanings.get(f.name)
            if not meaning:
                self.problems.append(f"[\"{entry.key}\"] fields.{f.name} has no meaning")
            row = [f"|[[{member.anchor}]]`{f.name}`", f"|{code(annotation(f.type))}"]
            if with_default:
                default = "required" if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING \
                    else code(repr(f.default if f.default is not dataclasses.MISSING else f.default_factory()))  # type: ignore[misc]
                row.append(f"|{default}")
            row.append(f"|{cell((meaning or '').strip())}")
            out += [*row, ""]
        return out + ["|===", ""]

    def attributes(self, entry: Entry, members: list[Entry]) -> list[str]:
        meanings = self.note(entry.key).get("attributes", {})
        names = [m.title for m in members]
        for extra in sorted(set(meanings) - set(names)):
            self.problems.append(f"[\"{entry.key}\"] attributes.{extra}: no such attribute")
        out = [f".Attributes of `{entry.title}`", '[cols="2,3,7",options="header"]', "|===", "|Attribute |Type |Meaning", ""]
        for member in members:
            meaning = meanings.get(member.title)
            if not meaning:
                self.problems.append(f"[\"{entry.key}\"] attributes.{member.title} has no meaning")
            out += [f"|[[{member.anchor}]]`{member.title}`", f"|{code(member.obj)}", f"|{cell((meaning or '').strip())}", ""]
        return out + ["|===", ""]

    def prop(self, entry: Entry) -> list[str]:
        note = self.note(entry.key)
        prop = entry.obj
        returns = annotation(inspect.signature(prop.fget).return_annotation).replace("'", "")
        return [f"[#{entry.anchor}]", f"=== `{entry.title}`", "", "[source,python]", "----",
                f"@property {entry.title} -> {returns}", "----", "", self.text(entry.key, note), ""]

    def function(self, entry: Entry, level: str) -> list[str]:
        note = self.note(entry.key)
        func = callable_of(entry)
        assert func is not None
        out = [f"[#{entry.anchor}]", f"{level} `{entry.title}`", "", "[source,python]", "----",
               signature_line(entry, func), "----", ""]
        if entry.kind == "function":
            out += [f"From `{entry.access}`.", ""]
        out += [self.text(entry.key, note), ""]
        if inspect.iscoroutinefunction(func):
            out += ["A coroutine: call it with `await`.", ""]
        # Scope
        sig = inspect.signature(func)
        source = source_name(func)
        if "scope" in sig.parameters and (entry.page in ("memory", "namespaces") or note.get("scope")):
            facts = []
            reached = self.raises.reached(source, forwards_scope=True) if source in self.raises.functions else []
            # Workbench methods can select another run by id, and a grant-bound
            # session can choose a conversation differently from a program scope.
            workbench = isinstance(getattr(nam.Memory, entry.access.split(".")[-1], None), property)
            if f"{nam_args.__name__}._conversation" in reached and not workbench:
                facts.append("`conversation_id` is required: without it the call raises `ValueError`.")
            if self.raises.refuses_conversation(source):
                facts.append("`conversation_id` must be `None`: with one the call raises `ValueError`.")
            if "neo4j_agent_memory.retention._user" in reached:
                facts.append("The shared scope (`user_id` `''`) is refused with `ValueError`.")
            out += ["*Scope.* " + " ".join([*facts, self.text(entry.key, note, "scope")]), ""]
        elif note.get("scope"):
            self.problems.append(f"[\"{entry.key}\"] has a scope note but takes no scope")
        if note.get("needs"):
            out += ["*Needs.* " + note["needs"].strip(), ""]
        out += self.params(entry, note, sig, func)
        ret = annotation(sig.return_annotation).replace("'", "")
        if entry.kind == "constructor":
            ret = "None"
        if ret and ret != "None":
            out += [f"*Returns* {code(ret)}. " + self.text(entry.key, note, "returns"), ""]
        elif note.get("returns"):
            out += ["*Returns* nothing. " + note["returns"].strip(), ""]
        out += self.raise_table(entry.key, note, func, entry)
        return out

    def params(self, entry: Entry, note: dict[str, Any], sig: inspect.Signature, func: Callable[..., Any]) -> list[str]:
        meanings = note.get("params", {})
        params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
        names = [p.name for p in params]
        for extra in sorted(set(meanings) - set(names)):
            self.problems.append(f"[\"{entry.key}\"] params.{extra}: no such parameter")
        if not params:
            return []
        out = [f".Parameters of `{entry.title}`", '[cols="2,3,2,6",options="header"]', "|===",
               "|Parameter |Type |Default |Meaning", ""]
        for p in params:
            meaning = meanings.get(p.name)
            if not meaning:
                self.problems.append(f"[\"{entry.key}\"] params.{p.name} has no meaning")
            name = {inspect.Parameter.VAR_KEYWORD: f"**{p.name}", inspect.Parameter.VAR_POSITIONAL: f"*{p.name}"}.get(p.kind, p.name)
            keyword = " (keyword only)" if p.kind is inspect.Parameter.KEYWORD_ONLY else ""
            default = "required" if p.default is inspect.Parameter.empty else code(default_text(func, p))
            if p.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
                default = "none"
            out += [f"|{code(name)}{keyword}", f"|{code(annotation(p.annotation))}", f"|{default}",
                    f"|{cell((meaning or '').strip())}", ""]
        return out + ["|===", ""]

    def raise_table(self, key: str, note: dict[str, Any], func: Callable[..., Any], entry: Entry) -> list[str]:
        source = source_name(func)
        found = self.raises.raises(source) if source in self.raises.functions else []
        written = note.get("raises", {})
        ignored = note.get("ignore", {})
        for name in found:
            if name not in written and name not in ignored:
                self.problems.append(f"[\"{key}\"] the source raises {name}: describe it in raises.{name} or say in ignore.{name} why it cannot reach a caller")
        for name in list(written) + list(ignored):
            if name not in found:
                self.problems.append(f"[\"{key}\"] raises or ignore names {name}, which the source does not raise")
        shown = [name for name in found if name in written]
        if not shown:
            return []
        out = [f".Errors `{entry.title}` raises", '[cols="2,7",options="header"]', "|===", "|Error |When", ""]
        for name in shown:
            target = f"xref:reference/errors.adoc#{anchor(name)}[`{name}`]" if hasattr(nam_errors, name) else f"`{name}`"
            out += [f"|{target}", f"|{cell(written[name].strip())}", ""]
            self.raised_by_calls.setdefault(name, []).append(entry)
        return out + ["|===", ""]

    def constant(self, entry: Entry) -> list[str]:
        note = self.note(entry.key)
        value = entry.obj
        if isinstance(value, (tuple, int, str)):
            shown = repr(value)
        else:
            shown = f"a read-only mapping of {len(value)} tool names to their specifications"
        return [f"[#{entry.anchor}]", f"== {code(entry.title)}", "", f"From `{entry.access}`. Value: {code(shown)}.", "",
                self.text(entry.key, note), ""]

    def tool(self, entry: Entry) -> list[str]:
        note = self.note(entry.key)
        spec = entry.obj
        params = spec["parameters"]
        group = "default set (`MEMORY_TOOLS`)" if entry.title in nam_tools.MEMORY_TOOLS else "reasoning set (`REASONING_TOOLS`)"
        writes = "writes into the bound scope's conversation" if entry.title == "memory_remember" or entry.title in nam_tools.REASONING_TOOLS else "reads"
        out = [f"[#{entry.anchor}]", f"=== `{entry.title}`", "", f"In the {group}; it {writes}.", "",
               self.text(entry.key, note), "", "The description the model sees:", "", "[quote]", _verbatim(spec["description"]), ""]
        out += [f".Arguments of `{entry.title}`", '[cols="2,2,2,6",options="header"]', "|===",
                "|Argument |JSON type |Required |Constraint and description (as the model sees it)", ""]
        for name, prop in params["properties"].items():
            limits = []
            if "enum" in prop:
                limits.append("one of " + ", ".join(f"`{v}`" for v in prop["enum"]))
            if "minimum" in prop:
                limits.append(f"at least {prop['minimum']}")
            if "maximum" in prop:
                limits.append(f"at most {prop['maximum']}")
            text = (("; ".join(limits).capitalize() + ". ") if limits else "") + _verbatim(prop["description"])
            out += [f"|`{name}`", f"|`{prop['type']}`", f"|{'yes' if name in params['required'] else 'no'}", f"|{cell(text)}", ""]
        out += ["|===", ""]
        extra = "refused" if params.get("additionalProperties") is False else "accepted"
        out += [f"Any other argument is {extra}.", ""]
        keys = note.get("result_keys")
        if not keys:
            self.problems.append(f"[\"{entry.key}\"] has no result_keys")
        out += ["*Result.* " + self.text(entry.key, note, "result"), ""]
        return out

    def hierarchy(self, entries: list[Entry]) -> list[str]:
        classes = [entry.obj for entry in entries]
        lines = [".The error classes", ""]

        def walk(cls: type, depth: int) -> None:
            also = [base.__name__ for base in cls.__bases__ if base not in classes and base is not Exception]
            suffix = f" (also a `{'`, `'.join(also)}`)" if also else ""
            lines.append(f"{'*' * depth} xref:reference/errors.adoc#{anchor(cls.__name__)}[`{cls.__name__}`]{suffix}")
            for sub in classes:
                if sub.__bases__ and sub.__bases__[0] is cls:
                    walk(sub, depth + 1)

        for cls in classes:
            if cls.__bases__[0] not in classes:
                walk(cls, 1)
        return lines + [""]

    def raised_by(self, entry: Entry) -> list[str]:
        """The documented calls whose source raises this error."""
        callers = self.raised_by_calls.get(entry.obj.__name__, [])
        if not callers:
            return ["Raised by no call documented in this reference.", ""]
        links = [f"xref:reference/{member.page}.adoc#{member.anchor}[`{_display(member)}`]" for member in callers]
        return ["Raised by: " + ", ".join(links) + ".", ""]


def _verbatim(text: str) -> str:
    """Text shown exactly as the model sees it: no typographic quotes or other replacements."""
    assert "+" not in text, text
    return f"+{text}+"


def _display(entry: Entry) -> str:
    if entry.kind == "constructor":
        return f"{entry.access}()"
    if entry.kind == "class":
        return entry.title
    if entry.kind == "method":
        return f"{entry.access}.{entry.title}" if entry.access else entry.title
    return entry.title


def _import_path(entry: Entry) -> str:
    cls = entry.obj
    if entry.export_module:
        return entry.export_module
    if cls.__name__ in nam.__all__:
        return "neo4j_agent_memory"
    if cls.__name__ in nam_stores.__all__:
        return "neo4j_agent_memory.stores"
    return cls.__module__


# --- Checks on the notes that need no page ---------------------------------------------------


_CONFIG_NAME = re.compile(r"`([a-z_]+)\.([a-z_]+)`")
_CONFIG_ANCHOR = re.compile(r"xref:reference/configuration\.adoc#(config-[a-z-]+)")


def check_note_text(key: str, text: str, problems: list[str]) -> None:
    """Configuration names and anchors a note mentions must exist."""
    config = MemoryConfig().to_dict()
    sections = {name.split(".")[0] for name in config}
    for section, value in _CONFIG_NAME.findall(text):
        if section in sections and f"{section}.{value}" not in config:
            problems.append(f"[\"{key}\"] names `{section}.{value}`, which is not a configuration value")
    for target in _CONFIG_ANCHOR.findall(text):
        if target.removeprefix("config-").replace("-", "_") not in sections:
            problems.append(f"[\"{key}\"] links {target}, which the configuration reference does not have")
    for word in ("ADR", "phase", "queue row", "docs/candidates", "DESIGN.md", "ratchet", "BEAM"):
        if re.search(rf"\b{re.escape(word)}\b", text, re.I if word == "phase" else 0):
            problems.append(f"[\"{key}\"] mentions internal history ({word!r})")


def _walk_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


# --- Entry points ----------------------------------------------------------------------------


def render() -> dict[str, str]:
    """Every partial's path name and text. Raises SystemExit listing every problem."""
    notes = tomllib.loads(NOTES.read_text(encoding="utf-8"))
    pages = inventory()
    renderer = Renderer(notes, Raises(SRC))
    # The errors page last: each error lists the calls that raise it, found while rendering the others.
    order = [page for page in pages if page != "errors"] + ["errors"]
    out = {f"api-{page}.adoc": renderer.page(page, pages[page]) for page in order}
    problems = renderer.problems
    for page, entries in pages.items():
        anchors = [entry.anchor for entry in all_entries({page: entries})]
        for twice in sorted({a for a in anchors if anchors.count(a) > 1}):
            problems.append(f"page {page}: two objects have the anchor {twice}")
    keys = {entry.key for entry in all_entries(pages) if entry.kind not in ("field", "attribute")}
    for extra in sorted(set(notes) - keys):
        problems.append(f"[\"{extra}\"]: a note for an object that is not in the public API")
    for key, note in notes.items():
        for text in _walk_strings(note):
            check_note_text(key, text, problems)
    if problems:
        raise SystemExit("API reference:\n  " + "\n  ".join(dict.fromkeys(problems)))
    return out


_INTERNAL = re.compile(r"ADR \d+|\b20\d\d-\d\d-\d\d\b|docs/candidates|DESIGN\.md|queue rows?\b|\brows? \d+\b|spike|"
                       r"phase[- ]\d|ratchet|BEAM|owner|decisions?-20|section \d+(\.\d+)*|NAMS|\bthe core\b|\bTCK\b", re.I)


def audit() -> str:
    """How many public objects there are, and how many of their docstrings could serve as public text."""
    pages = inventory()
    counts: dict[str, int] = {}
    with_doc = missing = internal = 0
    flagged: list[str] = []
    for entry in all_entries(pages):
        counts[entry.kind] = counts.get(entry.kind, 0) + 1
        if entry.kind in ("field", "attribute", "constant", "tool"):
            continue
        target = entry.obj if entry.kind != "constructor" else entry.obj.__dict__["__init__"]
        if entry.kind == "property":
            target = entry.obj.fget
        doc = inspect.getdoc(target) if entry.kind != "constructor" else (target.__doc__ or None)
        if entry.kind == "class" and doc == inspect.getdoc(type(entry.obj).__mro__[0]):
            doc = None
        if entry.kind == "class" and dataclasses.is_dataclass(entry.obj) and doc and doc.startswith(entry.obj.__name__ + "("):
            doc = None  # the dataclass's generated signature, not a docstring
        if not doc:
            missing += 1
            flagged.append(f"no docstring: {entry.key}")
        elif _INTERNAL.search(doc):
            internal += 1
            flagged.append(f"internal references: {entry.key}")
        else:
            with_doc += 1
    total = sum(counts.values())
    documented = sum(n for kind, n in counts.items() if kind not in ("field", "attribute", "constant", "tool"))
    lines = [f"public objects: {total} ({', '.join(f'{n} {kind}' for kind, n in sorted(counts.items()))})",
             f"objects that carry a docstring in Python (classes, callables, properties): {documented}",
             f"  docstring usable as public text, by this heuristic: {with_doc}",
             f"  docstring citing internal records (ADRs, dates, candidate files, rows, NAMS, 'the core'): {internal}",
             f"  no docstring: {missing}", ""]
    return "\n".join(lines + flagged) + "\n"


def main(argv: list[str]) -> int:
    if argv[1:] == ["--audit"]:
        print(audit(), end="")
        return 0
    texts = render()
    if argv[1:] == ["--check"]:
        stale = [name for name, text in texts.items()
                 if not (OUT_DIR / name).exists() or (OUT_DIR / name).read_text(encoding="utf-8") != text]
        if stale:
            print(f"stale: {', '.join(stale)}: run `uv run python docs/tools/generate_api_reference.py`", file=sys.stderr)
            return 1
        return 0
    if argv[1:]:
        print("usage: generate_api_reference.py [--check | --audit]", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (OUT_DIR / name).write_text(text, encoding="utf-8")
        print(f"wrote {OUT_DIR / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
