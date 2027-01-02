"""Render the API reference's entries and their hand-written notes as AsciiDoc."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
import sys
from typing import Any, Callable, Iterator, Mapping

import neo4j_agent_memory as nam
from neo4j_agent_memory import errors as nam_errors
from neo4j_agent_memory import stores as nam_stores
from neo4j_agent_memory import tools as nam_tools
from neo4j_agent_memory.config import MemoryConfig
from neo4j_agent_memory.namespaces import _args as nam_args

from api_exceptions import Raises
from api_inventory import Entry, _dedent, anchor, callable_of

# The pages of classes a caller constructs: their field tables show each default, and each class
# lists the errors its construction raises.
CALLER_BUILT_PAGES = frozenset({"scope", "sync"})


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
    if len(text) <= 60 and " at 0x" not in text:
        return text
    named = _default_sources(func).get(param.name)
    if named is None and " at 0x" in text:
        raise ValueError(f"{func.__qualname__}: the default of `{param.name}` shows a memory address "
                         "and its source cannot be read")
    return named or text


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
        if entry.kind == "function":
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
        if entry.page in CALLER_BUILT_PAGES:
            out += self.constructor_raises(entry)
        if entry.calls is not None:
            out += self.session_calls(entry.calls, note)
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

    def session_calls(self, delegated: Mapping[str, tuple[str, ...]], note: dict[str, Any]) -> list[str]:
        """Link the explicitly delegated calls to their signatures, grouped by feature setting."""
        requirements = {}
        for setting, calls in note.get("calls", {}).items():
            for call in calls:
                if call in requirements:
                    self.problems.append(f"MemorySession.{call} has two settings")
                requirements[call] = setting
        out = ['[cols="2,5",options="header"]', "|===", "|Feature settings |Session calls and their signatures", ""]
        for namespace, methods in delegated.items():
            links: dict[str, list[str]] = {}
            for method in methods:
                call = f"{namespace}.{method}" if namespace else method
                setting = requirements.pop(call, None)
                if not setting:
                    self.problems.append(f"MemorySession.{call} has no feature setting note")
                    continue
                page = "namespaces" if namespace else "memory"
                target = anchor(namespace or "memory", method)
                links.setdefault(setting, []).append(f"xref:reference/{page}.adoc#{target}[`session.{call}`]")
            for setting, calls in links.items():
                out += [f"|{cell(setting)}", "|" + ", ".join(calls), ""]
        for extra in sorted(requirements):
            self.problems.append(f"MemorySession.{extra} is not a delegated call")
        return out + ["|===", ""]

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
        with_default = entry.page in CALLER_BUILT_PAGES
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
            if f"{nam_args.__name__}._conversation" in reached and not entry.workbench:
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
        if "example" in note:
            # A grant builder's note holds the example ids used on the scope page: execute it.
            grants = func(**note["example"])
            values = [f"`{g.permission}` on `{g.space}`" + (f" (`{g.part}`)" if g.part else "") for g in grants]
            out += ["*Grants.* " + ", ".join(values) + ".", ""]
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
