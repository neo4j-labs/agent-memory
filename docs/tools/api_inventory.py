"""Discover the entries of the API reference: every public object, and the page that documents it.

What the public API is (the line `inventory()` draws):

- the installed package version, `neo4j_agent_memory.__version__`;
- `Memory`: its constructor, the attributes its constructor sets without a leading underscore,
  and its methods without a leading underscore;
- the public functions of `neo4j_agent_memory.engine`, on the Memory page;
- the namespaces: each attribute of `Memory` that its constructor sets to an object of a class
  of `neo4j_agent_memory.namespaces` (`short_term`, `long_term`, `reasoning`, `retention`),
  and that class's methods without a leading underscore;
- `Scope`, the three value types that bind a session, the grant builders (`spaces.grants_*`
  and `spaces.grant_admin`), `spaces.check`, `spaces.readable` and the methods bound on
  `MemorySession` by the session module;
- the result types: the classes `neo4j_agent_memory` exports from `neo4j_agent_memory.models`,
  and `SchemaStatus`; their fields, properties and methods, except `from_row`, which builds a
  result from a stored row for the library's own queries;
- sync: the remote protocol `MemoryRemote`, its `PullRequest`, `RemoteInfo` and `Ack`,
  `http_remote.HttpRemote` and its inherited methods, `reference_server.create_app`,
  the slice types `SliceBudget` and `SliceInfo`, and the
  outbox types `JournalEntry` and `PushReport`;
- the errors: every exception class in `neo4j_agent_memory.errors`, exported or not;
- the stores: what `neo4j_agent_memory.stores` exports, `setup` and `migrate`, and the
  public functions of `neo4j_agent_memory.snapshot`;
- the stand-ins: what `neo4j_agent_memory.testing` exports and their own public methods;
- the tools: what `neo4j_agent_memory.tools` exports, and each tool's schema.

Left out, and covered elsewhere: the configuration classes (the configuration reference,
`generate_config_reference.py`), and the modules for synchronous code, framework adapters and
tracing (`sync`, `api`, `graphrag`, `tracing`), which their how-to pages document.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import inspect
import re
from typing import Any, Callable, Iterator, Mapping

import neo4j_agent_memory as nam
from neo4j_agent_memory import engine as nam_engine
from neo4j_agent_memory import errors as nam_errors
from neo4j_agent_memory import memory as nam_memory
from neo4j_agent_memory import models as nam_models
from neo4j_agent_memory import outbox as nam_outbox
from neo4j_agent_memory import remote as nam_remote
from neo4j_agent_memory import session as nam_session
from neo4j_agent_memory import slices as nam_slices
from neo4j_agent_memory import snapshot as nam_snapshot
from neo4j_agent_memory import spaces as nam_spaces
from neo4j_agent_memory import stores as nam_stores
from neo4j_agent_memory import testing as nam_testing
from neo4j_agent_memory import tools as nam_tools

PAGES = ("memory", "namespaces", "scope", "results", "sync", "errors", "stores", "tools", "model-outputs")


# --- The inventory ------------------------------------------------------------------------


class Entry:
    """One documented object."""

    def __init__(self, key: str, kind: str, page: str, anchor: str, obj: Any = None, parent: str | None = None,
                 title: str = "", access: str = "", export_module: str | None = None,
                 workbench: bool = False, calls: Mapping[str, tuple[str, ...]] | None = None) -> None:
        self.key = key  # the qualified name, and the key of its note
        self.kind = kind  # class, constructor, method, function, property, field, attribute, constant, tool
        self.page = page
        self.anchor = anchor
        self.obj = obj
        self.parent = parent
        self.title = title
        self.access = access  # how a reader reaches it, such as `memory.short_term`
        self.export_module = export_module
        self.workbench = workbench  # a method of a namespace that Memory builds on first use
        self.calls = calls  # the calls a session delegates, by namespace ("" for its own methods)
        self.members: list[Entry] = []


def anchor(*parts: str) -> str:
    return "api-" + "-".join(re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-") for part in parts)


def _source_order(cls: type) -> list[str]:
    """The names a class body defines, in the order it defines them."""
    return list(cls.__dict__)


def _public_methods(cls: type, *, inherited: bool = False) -> Iterator[tuple[str, Any]]:
    # Include methods from local base classes such as the HTTP transport mixins.
    classes = (cls, *(owner for owner in cls.__mro__[1:] if inherited and
                      (dataclasses.is_dataclass(owner)
                       or owner.__module__ in (cls.__module__, "neo4j_agent_memory._http"))))
    for name in dict.fromkeys(name for owner in classes for name in _source_order(owner)):
        if name.startswith("_") or name == "from_row":
            continue
        member = inspect.getattr_static(cls, name)
        if isinstance(member, (staticmethod, classmethod, property)) or inspect.isfunction(member):
            yield name, member


def _init_attributes(cls: type) -> list[tuple[str, str]]:
    """(name, type) of each attribute without a leading underscore that the class's own
    `__init__` sets, in order; the type is the annotation of the parameter of the same name,
    or the class the attribute is built from."""
    init = cls.__dict__.get("__init__")
    if init is None:
        return []
    tree = ast.parse(_dedent(inspect.getsource(init)))
    annotations = {name: param.annotation if isinstance(param.annotation, str) else param.annotation.__name__
                   for name, param in inspect.signature(init).parameters.items()
                   if param.annotation is not inspect.Parameter.empty}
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
                    if not kind:
                        raise ValueError(f"{cls.__qualname__}.{target.attr}: no annotation or constructor "
                                         "call gives this public attribute a type")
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


def _add_constructor(entry: Entry) -> None:
    """The constructor of a class the caller builds: its own `__init__`, unless the class is a
    protocol, or a dataclass, whose fields already say what it takes."""
    cls = entry.obj
    if ("__init__" in cls.__dict__ and not getattr(cls, "_is_protocol", False)
            and not dataclasses.is_dataclass(cls)):
        name = cls.__name__
        entry.members.append(Entry(f"{entry.key}.__init__", "constructor", entry.page, anchor(name, "constructor"),
                                   cls, entry.key, f"{name}()", access=name))


def _exports(module: Any, page: str) -> Iterator[Entry]:
    """A module's exported functions and classes with their constructors and methods."""
    prefix = module.__name__.rsplit(".", 1)[-1]
    for name in module.__all__:
        obj = getattr(module, name)
        key = f"{prefix}.{name}"
        if isinstance(obj, type):
            entry = Entry(key, "class", page, anchor(name), obj, title=name, access=name)
            _add_constructor(entry)
            for member_name, member in _public_methods(obj):
                kind = "property" if isinstance(member, property) else "method"
                entry.members.append(Entry(f"{key}.{member_name}", kind, page, anchor(name, member_name),
                                           getattr(obj, member_name), key,
                                           member_name if kind == "property" else f"{member_name}()", access=name))
        else:
            entry = Entry(key, "function", page, anchor(name), obj, title=f"{name}()",
                          access=module.__name__)
        yield entry


def inventory() -> dict[str, list[Entry]]:
    pages: dict[str, list[Entry]] = {page: [] for page in PAGES}

    pages["memory"].append(Entry("__version__", "constant", "memory", anchor("version"), nam.__version__,
                                 title="__version__", access="neo4j_agent_memory"))

    # memory: the Memory class, its constructor, attributes and verbs.
    memory = Entry("Memory", "class", "memory", anchor("memory"), nam.Memory, title="Memory")
    _add_constructor(memory)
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
        workbench = isinstance(inspect.getattr_static(nam.Memory, attribute, None), property)
        for base in cls.__mro__:
            for name, member in _public_methods(base):
                if name in seen:
                    continue
                seen.add(name)
                namespace.members.append(Entry(f"{kind}.{name}", "method", "namespaces", anchor(attribute, name),
                                               getattr(cls, name), kind, f"{name}()", access=f"memory.{attribute}",
                                               workbench=workbench))
        pages["namespaces"].append(namespace)

    # scope and sessions
    for cls in (nam.Scope, nam.Principal, nam.Grant, nam.SessionContext):
        name = cls.__name__
        entry = Entry(name, "class", "scope", anchor(name), cls, title=name, access=name)
        _add_dataclass_members(entry, cls, "scope")
        pages["scope"].append(entry)

    pages["scope"].append(Entry("MemorySession", "class", "scope", anchor("MemorySession"),
                                nam_session.MemorySession, title="MemorySession",
                                calls=nam_session.DELEGATED_CALLS))
    for name, obj in vars(nam_spaces).items():
        if name.startswith("grants_") or name in {"grant_admin", "check", "readable"}:
            pages["scope"].append(Entry(f"spaces.{name}", "function", "scope", anchor(name), obj,
                                        title=f"{name}()", access=nam_spaces.__name__))

    # results: what the package exports from models, in the order models defines them, and SchemaStatus.
    exported = set(nam.__all__)
    result_classes = [(cls, nam.__name__) for name, cls in vars(nam_models).items()
                      if isinstance(cls, type) and cls.__module__ == nam_models.__name__ and name in exported]
    result_classes.append((nam.SchemaStatus, nam.__name__))
    for cls, module in result_classes:
        entry = Entry(cls.__name__, "class", "results", anchor(cls.__name__), cls,
                      title=cls.__name__, export_module=module)
        _add_dataclass_members(entry, cls, "results")
        pages["results"].append(entry)

    # Only building this inventory needs the optional sync and server dependencies.
    from neo4j_agent_memory.http_remote import HttpRemote
    from neo4j_agent_memory.reference_server import create_app

    for cls in (nam_remote.MemoryRemote, HttpRemote, nam_remote.RemoteInfo, nam_remote.PullRequest, nam_remote.Ack,
                nam_slices.SliceBudget, nam_slices.SliceInfo, nam_outbox.JournalEntry, nam_outbox.PushReport):
        entry = Entry(cls.__name__, "class", "sync", anchor(cls.__name__), cls, title=cls.__name__)
        _add_constructor(entry)
        _add_dataclass_members(entry, cls, "sync")
        pages["sync"].append(entry)
    pages["sync"].append(Entry("reference_server.create_app", "function", "sync", anchor("create_app"),
                               create_app, title="create_app()", access=create_app.__module__))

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
    pages["stores"].extend(_exports(nam_stores, "stores"))
    pages["model-outputs"].extend(_exports(nam_testing, "model-outputs"))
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


# --- The audit ------------------------------------------------------------------------------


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
