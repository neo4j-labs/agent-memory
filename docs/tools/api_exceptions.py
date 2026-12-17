"""Follow calls in the package source to find exceptions and scope checks for the API reference."""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

# Exceptions that a `raise` names but that are not errors a caller handles: a broken invariant.
NOT_CALLER_ERRORS = frozenset({"AssertionError", "NotImplementedError"})


def _is_error_name(name: str) -> bool:
    """Whether a name is an exception class's, by the package's naming."""
    return name.endswith(("Error", "Exception"))


def _caller_error(name: str) -> bool:
    """Whether an exception class raised by name is one a caller can receive."""
    return _is_error_name(name) and name not in NOT_CALLER_ERRORS


class _Instance(NamedTuple):
    """A receiver's class, distinct from a name bound to the constructor itself."""
    owner: str
    # A type hint identifies a namespace owner without assuming every supplied
    # object's other methods and callbacks have the package implementation.
    namespaces_only: bool = False


_Binding = str | _Instance | None
_Bindings = dict[str, _Binding]

_MEMORY = "neo4j_agent_memory.memory.Memory"
_SESSION = "neo4j_agent_memory.session.MemorySession"
_OWNERS = {_MEMORY: _MEMORY, "neo4j_agent_memory.Memory": _MEMORY, _SESSION: _SESSION}


class Raises:
    """An index of every function and method in the package, with the `raise` statements in
    each and the calls each makes that resolve to another function of the package.

    A call resolves when it names (or is passed, to call later) a function of the same module, an imported name, an attribute
    of an imported module, a method of the same class (`self.m()`), a method on a local instance
    of a package class (`obj.m()` after `obj = Class()`), a method of `Memory` from a namespace
    (`self._m.m()`), or a namespace method of a known memory or session instance. Calls through an
    object the package does not define (the store, the embedder, the LLM) do not resolve: what
    those raise passes through unchanged, which the pages say once rather than per call."""

    def __init__(self, root: Path, namespaces: Mapping[str, type] | None = None) -> None:
        namespaces = namespaces or {}
        self.namespaces = {name: _Instance(f"{cls.__module__}.{cls.__name__}")
                           for name, cls in namespaces.items()}
        self.namespace_classes = {f"{base.__module__}.{base.__name__}"
                                  for cls in namespaces.values() for base in cls.__mro__ if base is not object}
        self.fields: dict[str, _Instance | None] = {}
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
                elif isinstance(node, ast.If) and self._resolve(node.test, table) == "typing.TYPE_CHECKING":
                    for item in node.body:
                        if isinstance(item, (ast.Import, ast.ImportFrom)):
                            self._import(module, item, table)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qualified = f"{module}.{node.name}"
                    table[node.name] = qualified
                    if isinstance(node, ast.ClassDef):
                        self.classes.add(qualified)
                        self._owner_fields(qualified, node, table)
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

    def _owner(self, annotation: ast.expr | None, bindings: _Bindings) -> _Instance | None:
        """A parameter or field declared to hold a memory or session."""
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            name = bindings.get(annotation.value)
        else:
            name = self._resolve(annotation, bindings)
        return _Instance(_OWNERS[name], namespaces_only=True) if isinstance(name, str) and name in _OWNERS else None

    def _owner_fields(self, cls: str, node: ast.ClassDef, bindings: _Bindings) -> None:
        """Namespaces store their typed memory argument in self._m. Mixins declare the field."""
        def record(name: str, owner: _Instance | None) -> None:
            field = f"{cls}.{name}"
            if name == "_m" and cls in self.namespace_classes and owner is not None and owner.owner == _MEMORY:
                owner = _Instance(_MEMORY)
            if owner or field in self.fields:
                self.fields[field] = owner

        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                record(item.target.id, self._owner(item.annotation, bindings))
            elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
                args = item.args.posonlyargs + item.args.args + item.args.kwonlyargs
                parameters = {arg.arg: self._owner(arg.annotation, bindings) for arg in args}
                for stmt in item.body:
                    if not isinstance(stmt, ast.Assign):
                        continue
                    owner = parameters.get(stmt.value.id) if isinstance(stmt.value, ast.Name) else None
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            parameters[target.id] = owner
                        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                            record(target.attr, owner)

    def _resolve(self, expr: ast.expr | None, bindings: _Bindings) -> _Binding:
        if isinstance(expr, ast.Name):
            return bindings.get(expr.id)
        if isinstance(expr, ast.Call):
            target = self._resolve(expr.func, bindings)
            if isinstance(target, str):
                if target == f"{_MEMORY}.session":
                    return _Instance(_SESSION)
                if target in _OWNERS or target in self.classes:
                    return _Instance(_OWNERS.get(target, target))
        if isinstance(expr, ast.Attribute):
            owner = self._resolve(expr.value, bindings)
            if isinstance(owner, _Instance):
                if owner.owner in _OWNERS and expr.attr in self.namespaces:
                    return self.namespaces[expr.attr]
                if owner.namespaces_only and expr.attr != "session":
                    return None
                member = f"{owner.owner}.{expr.attr}"
                return self.fields.get(member, member)
            if isinstance(owner, str):
                return f"{owner}.{expr.attr}"
        return None

    def _context_binding(self, expr: ast.expr, bindings: _Bindings) -> _Instance | None:
        """A Memory context returns itself. A typed context manager yields its declared class."""
        binding = self._resolve(expr, bindings)
        if isinstance(binding, _Instance) and binding.owner == _MEMORY:
            return binding
        target = self._resolve(expr.func, bindings) if isinstance(expr, ast.Call) else None
        if not isinstance(target, str) or target not in self.functions:
            return None
        module, node, _ = self.functions[target]
        names = self.symbols[module]
        decorators = ("contextlib.contextmanager", "contextlib.asynccontextmanager")
        if (isinstance(node.returns, ast.Subscript) and isinstance(node.returns.value, ast.Name)
                and node.returns.value.id in ("Iterator", "AsyncIterator")
                and any(self._resolve(d, names) in decorators for d in node.decorator_list)):
            yielded = self._resolve(node.returns.slice, names)
            if isinstance(yielded, str) and yielded in self.classes:
                return _Instance(yielded)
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
        positional = node.args.posonlyargs + node.args.args
        receiver = positional[0] if cls and positional and positional[0].arg == "self" else None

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
                bindings[item.arg] = (_Instance(f"{module}.{cls}") if item is receiver
                                      else self._owner(item.annotation, bindings))
            elif isinstance(item, (ast.Import, ast.ImportFrom)):
                self._import(module, item, bindings)
            elif isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
                bindings[item.id] = None
            elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.withitem)):
                if isinstance(item, ast.withitem):
                    value: ast.expr | None = item.context_expr
                    targets = [item.optional_vars] if item.optional_vars else []
                else:
                    value = item.value
                    targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                if value is None:  # An annotation alone does not assign.
                    return
                yield from walk(value, bindings)
                binding = (self._context_binding(value, bindings) if isinstance(item, ast.withitem)
                           else self._resolve(value, bindings))
                for destination in targets:
                    yield from walk(destination, bindings)
                    if isinstance(destination, ast.Name):
                        bindings[destination.id] = binding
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
                        target = self._resolve(candidate, bindings)
                        if isinstance(target, str) and target in self.functions:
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
        aliases: dict[str, set[str]] = {}
        for item in ast.walk(node):
            if isinstance(item, ast.ExceptHandler) and item.name:
                bound.setdefault(item.name, set()).update(names(item.type))
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    if isinstance(item.value, ast.Name):
                        aliases.setdefault(item.value.id, set()).add(target.id)
                    elif isinstance(item.value, ast.Call) and (errors := names(item.value)):
                        bound.setdefault(target.id, set()).update(errors)

        # Each (variable, exception) pair propagates once, even around an alias cycle.
        pending = [(name, error) for name, errors in bound.items() for error in errors]
        while pending:
            name, error = pending.pop()
            for alias in aliases.get(name, ()):
                known = bound.setdefault(alias, set())
                if error not in known:
                    known.add(error)
                    pending.append((alias, error))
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
