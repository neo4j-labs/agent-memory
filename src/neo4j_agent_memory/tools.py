"""Memory tools an agent framework can register (ADR 0110).

Eight tool specifications, framework-neutral: `memory_remember`, `memory_search`,
`memory_context` and `memory_recall_traces` (the default set, `MEMORY_TOOLS`), and
`memory_start_trace`, `memory_add_step`, `memory_record_tool_call` and
`memory_complete_trace` (opt-in). Each is a name, a description and a JSON Schema for
its arguments (`TOOL_SPECS`). `default_tools()` chooses which to offer over a memory: the
default list leaves out a tool that needs an embedder over a memory whose `embedder` is
`None` (ADR 0243). `call_tool` and `call_tool_sync` run one over any `MemoryAPI` or
`SyncMemoryAPI`; `memory_tools()` returns them as neo4j-graphrag `Tool` objects.

The scope is bound by the caller, never chosen by a model: no tool parameter names a
user, a conversation or a workspace. Reads (`memory_search`, `memory_context`,
`memory_recall_traces`) run on the scope's user (`read="user"`, the default) or on the
scope as given (`read="conversation"`; `recall_traces` reads the user's traces across
conversations either way); writes run on the scope and need its `conversation_id`.

The context fits the given `token_budget`. Each search hit, recalled trace and line of
the Skills section is also cut to `TOOL_TEXT_CHARS` characters.

A model's mistake (an unknown or missing argument, an id outside the scope, a
read-only memory) comes back as `{"error": "..."}`, which the model can read. A
program's mistake (an unknown tool name, a write tool with no conversation) raises.

This module imports `neo4j_graphrag.tool` only inside `memory_tools()`; nothing else
beyond the standard library and core modules the package loads already.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from neo4j_agent_memory.api import MemoryAPI, SyncMemoryAPI, _bind, _require_async, _require_sync
from neo4j_agent_memory.context import SKILLS, clip
from neo4j_agent_memory.errors import AgentMemoryError
from neo4j_agent_memory.model_calls import estimate_tokens
from neo4j_agent_memory.models import Context, LegReport, SearchResult
from neo4j_agent_memory.scope import Scope, SessionContext

__all__ = [
    "MEMORY_TOOLS",
    "REASONING_TOOLS",
    "TOOL_SPECS",
    "TOOL_TEXT_CHARS",
    "call_tool",
    "call_tool_sync",
    "default_tools",
    "memory_tools",
    "render_hit",
]

MEMORY_TOOLS: tuple[str, ...] = ("memory_remember", "memory_search", "memory_context", "memory_recall_traces")
REASONING_TOOLS: tuple[str, ...] = (
    "memory_start_trace",
    "memory_add_step",
    "memory_record_tool_call",
    "memory_complete_trace",
)
# Per search hit, recalled trace or line of the Skills section.
TOOL_TEXT_CHARS = 1000
_SEARCH_DEFAULT_LIMIT = 5
_RECALL_DEFAULT_LIMIT = 3
_WRITES = frozenset({"memory_remember", *REASONING_TOOLS})
_READS = ("user", "conversation")


# A planner turns the model's checked arguments, the scope arguments and the
# token budget into the memory call's arguments, its keyword arguments and the result renderer.
_Planner = Callable[[Mapping[str, Any], tuple[Scope, ...], Any],
                    tuple[tuple[Any, ...], Mapping[str, Any], Callable[[Any], dict[str, Any]]]]


@dataclass(frozen=True)
class _Tool:
    """One memory tool: its specification (`name`, `description`, `parameters`: the text a
    model sees), the memory's call it makes as an attribute path (`_require_calls` checks the
    memory has it), how a model's checked arguments become that call, and whether it needs an
    embedder, which `default_tools()` reads to leave it out over a memory known to have none."""

    spec: dict[str, Any]
    call: tuple[str, ...]
    plan: _Planner
    needs_embedder: bool = False


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str], *,
          call: tuple[str, ...], plan: _Planner, needs_embedder: bool = False) -> _Tool:
    spec = {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
    }
    return _Tool(spec, call, plan, needs_embedder)


# Every tool, in one table keyed by each entry's own name. The descriptions and schemas are the only text this module puts in
# front of a model, changed only by a dated note on ADR 0110. A planner names renderers and
# helpers defined further down; it runs only when a tool is called.
_TOOLS: Mapping[str, _Tool] = MappingProxyType({tool.spec["name"]: tool for tool in (
    _tool(
        "memory_remember",
        "Store a short note in this user's memory so that later searches and later conversations can find it. "
        "Write the note as one self-contained statement in plain language, including any names and dates it depends on.",
        {"note": {"type": "string", "description": "The statement to store."}},
        ["note"],
        call=("remember",),
        plan=lambda a, scope, budget: (
            (*scope, [_note(a["note"])]), {}, lambda stored: {"stored": True, "id": stored[0].id}),
    ),
    _tool(
        "memory_search",
        "Search this user's memory for stored messages, facts, preferences and entities that match a query. "
        "Returns the best matches first, each with its kind and text.",
        {
            "query": {"type": "string", "description": "What to look for, in a few words or a question."},
            "limit": {
                "type": "integer",
                "description": "How many matches to return, from 1 to 20. Defaults to 5.",
                "minimum": 1,
                "maximum": 20,
            },
        },
        ["query"],
        call=("search",),
        plan=lambda a, scope, budget: (
            (a["query"], *scope), {"k": a.get("limit", _SEARCH_DEFAULT_LIMIT)}, _render_search),
    ),
    _tool(
        "memory_context",
        "Get the memory relevant to a question, assembled into one block of text with dates. "
        "Use it before answering a question that may depend on what this user said, asked for or decided earlier.",
        {"question": {"type": "string", "description": "The question to gather memory for."}},
        ["question"],
        call=("context",),
        plan=lambda a, scope, budget: ((a["question"], *scope, budget), {}, _render_context),
    ),
    # The name and its place in the default set are fixed by ADR 0243. The parameters, the
    # description and the result's keys live here, in _RECALL_DEFAULT_LIMIT and in
    # _render_runs, and nowhere else in the code.
    _tool(
        "memory_recall_traces",
        "Find this user's past runs most similar to a task, successful ones first, with what was done in each.",
        {
            "task": {"type": "string", "description": "The task you are about to work on, in one sentence."},
            "limit": {
                "type": "integer",
                "description": "How many past runs to return, from 1 to 10. Defaults to 3.",
                "minimum": 1,
                "maximum": 10,
            },
        },
        ["task"],
        call=("recall_traces",),
        plan=lambda a, scope, budget: (
            (a["task"], *scope), {"k": a.get("limit", _RECALL_DEFAULT_LIMIT)}, _render_runs),
        needs_embedder=True,
    ),
    _tool(
        "memory_start_trace",
        "Start recording a task you are about to work on, so that later runs of similar tasks can learn from how it went. "
        "Returns a trace id to pass to the other trace tools.",
        {"task": {"type": "string", "description": "The task, in one sentence."}},
        ["task"],
        call=("reasoning", "start_trace"),
        plan=lambda a, scope, budget: (
            (*scope, a["task"]), {}, lambda trace: {"trace_id": trace.id}),
    ),
    _tool(
        "memory_add_step",
        "Record one step of a task being recorded: what you thought, what you did and what you observed. "
        "Returns a step id to pass to memory_record_tool_call.",
        {
            "trace_id": {"type": "string", "description": "The id memory_start_trace returned."},
            "thought": {"type": "string", "description": "Your reasoning at this step."},
            "action": {"type": "string", "description": "What you did."},
            "observation": {"type": "string", "description": "What you observed as a result."},
        },
        ["trace_id"],
        call=("reasoning", "add_step"),
        plan=lambda a, scope, budget: (
            (*scope, a["trace_id"]),
            {"thought": a.get("thought"), "action": a.get("action"), "observation": a.get("observation")},
            lambda step: {"step_id": step.id, "step_number": step.step_number}),
    ),
    _tool(
        "memory_record_tool_call",
        "Record a tool call made during a recorded step, with its arguments, its result and whether it succeeded.",
        {
            "step_id": {"type": "string", "description": "The id memory_add_step returned."},
            "tool_name": {"type": "string", "description": "The name of the tool that was called."},
            "arguments": {"type": "object", "description": "The arguments it was called with."},
            "result": {"type": "string", "description": "What it returned, or the error it gave."},
            "status": {
                "type": "string",
                "description": "How the call ended.",
                "enum": ["success", "failure", "error", "timeout"],
            },
        },
        ["step_id", "tool_name"],
        call=("reasoning", "record_tool_call"),
        plan=lambda a, scope, budget: (
            (*scope, a["step_id"], a["tool_name"], dict(a.get("arguments") or {})),
            {"result": a.get("result"), "status": a.get("status", "success")},
            lambda call: {"tool_call_id": call.id}),
    ),
    _tool(
        "memory_complete_trace",
        "Finish recording a task, with how it ended.",
        {
            "trace_id": {"type": "string", "description": "The id memory_start_trace returned."},
            "outcome": {"type": "string", "description": "How the task ended, in one or two sentences."},
            "success": {"type": "boolean", "description": "Whether the task was accomplished."},
        },
        ["trace_id"],
        call=("reasoning", "complete_trace"),
        plan=lambda a, scope, budget: (
            (*scope, a["trace_id"]), {"outcome": a.get("outcome"), "success": a.get("success")},
            lambda trace: {"trace_id": trace.id, "completed": True}),
    ),
)})

# Read-only for callers; validation reads the private copies in _TOOLS, so changing what is
# exposed here (its nested dicts are plain) changes nothing a tool does.
TOOL_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {name: MappingProxyType(copy.deepcopy(tool.spec)) for name, tool in _TOOLS.items()}
)


# --- Rendering ----------------------------------------------------------------------


def render_hit(hit: Any, max_chars: int = TOOL_TEXT_CHARS) -> str:
    """The text of one search hit, white space collapsed, cut to `max_chars`.

    A message is `[YYYY-MM-DD, role] content` (its date in UTC), a fact its text, a
    preference `preference (category)`, an entity `name (type): description`, a trace
    `task -> outcome`; anything else its `text`, or `str(item)`. Reads only the
    attributes the protocol promises (`neo4j_agent_memory.api`)."""
    item = hit.item
    kind = getattr(hit, "kind", None)
    if kind == "message":
        created = getattr(item, "created_at", None)
        if isinstance(created, datetime):
            day = (created.astimezone(timezone.utc) if created.tzinfo else created).strftime("%Y-%m-%d")
            text = f"[{day}, {item.role}] {item.content}"
        else:
            text = f"[{item.role}] {item.content}"
    elif kind == "fact":
        text = item.text
    elif kind == "preference":
        category = getattr(item, "category", None)
        text = f"{item.preference} ({category})" if category else item.preference
    elif kind == "entity":
        text = f"{item.name} ({item.type})"
        if getattr(item, "description", None):
            text += f": {item.description}"
    elif kind == "trace":
        text = item.task
        if getattr(item, "outcome", None):
            text += f" -> {item.outcome}"
    else:
        text = item.text if isinstance(getattr(item, "text", None), str) else str(item)
    return clip(" ".join(str(text).split()), max_chars)


def _unavailable(legs: Sequence[LegReport], keep: Callable[[LegReport], bool]) -> list[str]:
    """One line per leg `keep` selects, saying why it did not run: the `unavailable` of a result."""
    return [f"{leg.kind} {leg.leg}: {leg.reason or leg.status}" for leg in legs if keep(leg)]


def _render_search(result: SearchResult) -> dict[str, Any]:
    """`memory_search`'s result. Legs switched off are the caller's choice, not a gap to tell
    the model about: only skipped legs are `unavailable`, since the other legs still ran."""
    return {
        "results": [{"kind": hit.kind, "id": hit.id, "text": render_hit(hit)} for hit in result.hits],
        "unavailable": _unavailable(result.legs, lambda leg: leg.status == "skipped"),
    }


def _render_context(ctx: Context) -> dict[str, Any]:
    """Keep the selected lines. Only the Skills section has an extra per-line tool limit."""
    if not any(len(line.text) > TOOL_TEXT_CHARS for section in ctx.sections if section.name == SKILLS
               for line in section.lines):
        return {"context": ctx.text, "tokens": ctx.tokens}
    text = "\n\n".join(clip(line.text, TOOL_TEXT_CHARS) if section.name == SKILLS else line.text
                       for section in ctx.sections for line in section.lines)
    return {"context": text, "tokens": estimate_tokens(text)}


def _render_runs(ctx: Context) -> dict[str, Any]:
    """`memory_recall_traces`'s result: the context's lines, each one past run (or a warning
    of a failed one) with white space collapsed and cut to `TOOL_TEXT_CHARS`, joined by blank
    lines as a context's text is; and `unavailable`, always present as in `memory_search`: the
    vector leg when it could not run (skipped with no embedder, or switched off in the
    configuration), else empty. The fulltext leg can find traces in either case."""
    lines = [clip(" ".join(str(line.text).split()), TOOL_TEXT_CHARS) for section in ctx.sections for line in section.lines]
    return {
        "context": "\n\n".join(lines),
        "unavailable": _unavailable(ctx.legs, lambda leg: leg.leg == "vector" and leg.status in ("skipped", "off")),
    }


def _note(note: str) -> dict[str, Any]:
    return {"role": "assistant", "content": note, "metadata": {"source": "memory_remember"}}


# --- Planning a call ------------------------------------------------------------------


@dataclass(frozen=True)
class _Plan:
    path: tuple[str, ...]  # the attribute path on the memory: ("search",) or ("reasoning", "add_step")
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]
    render: Callable[[Any], dict[str, Any]]


def _check_name(name: str) -> None:
    if name not in _TOOLS:
        raise ValueError(f"no memory tool named {name!r}; the tools are {list(_TOOLS)}")


def _check_program(name: str, scope: Scope | SessionContext, read: str) -> None:
    """The program's mistakes, raised: they are not the model's to fix."""
    _check_name(name)
    _check_binding(name, scope, read)


def _check_binding(name: str, scope: Scope | SessionContext, read: str) -> None:
    """The scope and `read` a known tool is bound with."""
    if not isinstance(scope, (Scope, SessionContext)):
        raise TypeError(f"scope must be a neo4j_agent_memory.Scope or SessionContext, got {type(scope).__name__}")
    if isinstance(scope, Scope) and scope._wide:
        raise ValueError("memory tools cannot bind a wide scope")
    if read not in _READS:
        raise ValueError(f"read must be one of {list(_READS)}, got {read!r}")
    if name in _WRITES and isinstance(scope, Scope) and scope.conversation_id is None:
        raise ValueError(f"{name} writes into a conversation: bind a Scope with a conversation_id")


def _validate(name: str, arguments: Any) -> dict[str, Any]:
    """The arguments as given, checked against the tool's schema. An optional argument
    given as null is taken as not given."""
    if not isinstance(arguments, Mapping):
        raise ValueError(f"{name}: the arguments must be an object, got {type(arguments).__name__}")
    schema = _TOOLS[name].spec["parameters"]
    properties = schema["properties"]
    given = {key: value for key, value in arguments.items() if not (value is None and key not in schema["required"])}
    for key in given:
        if key not in properties:
            raise ValueError(f"{name}: unknown argument {key!r}; the arguments are {list(properties)}")
    for key in schema["required"]:
        if key not in given:
            raise ValueError(f"{name}: missing required argument {key!r}")
    for key, value in given.items():
        _check_value(name, key, properties[key], value)
    return given


def _check_value(name: str, key: str, prop: Mapping[str, Any], value: Any) -> None:
    kind = prop["type"]
    if kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{name}: {key} must be a string, got {type(value).__name__}")
        if "enum" in prop and value not in prop["enum"]:
            raise ValueError(f"{name}: {key} must be one of {prop['enum']}, got {value!r}")
    elif kind == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name}: {key} must be an integer, got {value!r}")
        if "minimum" in prop and value < prop["minimum"]:
            raise ValueError(f"{name}: {key} must be at least {prop['minimum']}, got {value}")
        if "maximum" in prop and value > prop["maximum"]:
            raise ValueError(f"{name}: {key} must be at most {prop['maximum']}, got {value}")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{name}: {key} must be true or false, got {value!r}")
    elif kind == "object":
        if not isinstance(value, Mapping):
            raise ValueError(f"{name}: {key} must be an object, got {type(value).__name__}")
    else:  # pragma: no cover - every schema above uses the four types
        raise AssertionError(f"unknown schema type {kind!r}")


def _plan(name: str, arguments: Any, scope: tuple[Scope, ...], token_budget: int | None) -> _Plan:
    a = _validate(name, arguments)
    args, kwargs, render = _TOOLS[name].plan(a, scope, token_budget)
    return _Plan(_TOOLS[name].call, args, kwargs, render)


def _require_calls(memory: Any, names: Sequence[str], who: str) -> None:
    """A program's mistake, raised before any tool runs: the memory lacks a call one of the
    named tools makes, as an implementation of an older protocol lacks `recall_traces`.
    `default_tools()` and `memory_tools()` check when the tools are chosen, `call_tool` and
    `call_tool_sync` when one is called."""
    for name in names:
        target = memory
        for part in _TOOLS[name].call:
            target = getattr(target, part, None)
        if not callable(target):
            raise TypeError(f"{who}: the memory has no {'.'.join(_TOOLS[name].call)}(), which {name} calls; "
                            "leave the tool out or use a memory that provides it")


def _target(memory: Any, path: Sequence[str]) -> Any:
    target = memory
    for part in path:
        target = getattr(target, part)
    return target


def _error(error: BaseException) -> dict[str, Any]:
    return {"error": f"{type(error).__name__}: {error}"}


# --- Running a tool -------------------------------------------------------------------


async def call_tool(
    memory: Any, scope: Scope | SessionContext, name: str, arguments: Mapping[str, Any], *,
    read: str = "user", token_budget: int | None = None,
) -> dict[str, Any]:
    """Run one memory tool over an async memory (`MemoryAPI`) and return its result,
    or `{"error": ...}` for a mistake the model can correct."""
    _require_async(memory, "call_tool")
    _check_program(name, scope, read)
    _require_calls(memory, [name], "call_tool")
    target, scope_args = _bind(memory, scope, user_read=read == "user" and name not in _WRITES)
    try:
        plan = _plan(name, arguments, scope_args, token_budget)
        return plan.render(await _target(target, plan.path)(*plan.args, **plan.kwargs))
    except (AgentMemoryError, ValueError, TypeError) as error:
        return _error(error)


def call_tool_sync(
    memory: Any, scope: Scope | SessionContext, name: str, arguments: Mapping[str, Any], *,
    read: str = "user", token_budget: int | None = None,
) -> dict[str, Any]:
    """Run one memory tool over a synchronous memory (`SyncMemoryAPI`, such as
    `neo4j_agent_memory.sync.SyncMemory`); as `call_tool` otherwise."""
    _require_sync(memory, "call_tool_sync")
    _check_program(name, scope, read)
    _require_calls(memory, [name], "call_tool_sync")
    target, scope_args = _bind(memory, scope, user_read=read == "user" and name not in _WRITES)
    try:
        plan = _plan(name, arguments, scope_args, token_budget)
        return plan.render(_target(target, plan.path)(*plan.args, **plan.kwargs))
    except (AgentMemoryError, ValueError, TypeError) as error:
        return _error(error)


# --- Which tools to offer ------------------------------------------------------------

_UNKNOWN = object()


def default_tools(memory: MemoryAPI | SyncMemoryAPI, include: Sequence[str] | None = None) -> list[str]:
    """The names of the memory tools to offer over `memory`, checked.

    `include=None`: the default list for this memory, `MEMORY_TOOLS` less each tool that needs
    an embedder (`memory_recall_traces`) when the memory says it has none, that is when its
    public `embedder` attribute is `None`, as on the core's `Memory` and a `SyncMemory` over
    one. An object without the attribute cannot tell, and keeps those tools. A sequence is taken
    as written, `MEMORY_TOOLS` itself included. Either way every name must be a memory tool,
    named once, whose call the memory has. The framework adapters build their tools from it."""
    return _choose(memory, include, "default_tools")


def _choose(memory: Any, include: Sequence[str] | None, who: str) -> list[str]:
    if include is None:
        without_embedder = getattr(memory, "embedder", _UNKNOWN) is None
        names = [name for name in MEMORY_TOOLS if not (without_embedder and _TOOLS[name].needs_embedder)]
    else:
        names = list(include)
        if isinstance(include, str) or not names:
            raise ValueError("include must be a non-empty sequence of tool names")
        for name in names:
            _check_name(name)
        if len(set(names)) != len(names):
            raise ValueError(f"include names a tool twice: {names}")
    _require_calls(memory, names, who)
    return names


def memory_tools(
    memory: SyncMemoryAPI, scope: Scope | SessionContext, *, include: Sequence[str] | None = None,
    read: str = "user", token_budget: int | None = None,
) -> list[Any]:
    """The included memory tools as neo4j-graphrag `Tool` objects over a synchronous
    memory, in the order given. Each tool's `execute(**arguments)` returns the
    tool's result dict (see the module docstring). `include=None`, the default, is the
    default list for this memory: `MEMORY_TOOLS`, less `memory_recall_traces` over a memory
    with no embedder. A sequence, `MEMORY_TOOLS` itself included, is taken as written."""
    _require_sync(memory, "memory_tools")
    _bind(memory, scope)
    names = _choose(memory, include, "memory_tools")
    for name in names:
        _check_binding(name, scope, read)
    from neo4j_graphrag.tool import (  # pydantic only; none of neo4j, numpy, pandas
        BooleanParameter,
        IntegerParameter,
        ObjectParameter,
        StringParameter,
        Tool,
    )

    def parameter(prop: Mapping[str, Any], required: bool) -> Any:
        kind, description = prop["type"], prop["description"]
        if kind == "string":
            return StringParameter(description=description, required=required, enum=prop.get("enum"))
        if kind == "integer":
            return IntegerParameter(description=description, required=required,
                                    minimum=prop.get("minimum"), maximum=prop.get("maximum"))
        if kind == "boolean":
            return BooleanParameter(description=description, required=required)
        return ObjectParameter(description=description, required=required, properties={}, additional_properties=True)

    def executor(name: str) -> Callable[..., dict[str, Any]]:
        def execute(**kwargs: Any) -> dict[str, Any]:
            return call_tool_sync(memory, scope, name, kwargs, read=read, token_budget=token_budget)

        return execute

    tools = []
    for name in names:
        schema = _TOOLS[name].spec["parameters"]
        parameters = ObjectParameter(
            description=f"Parameters of {name}",
            properties={key: parameter(prop, key in schema["required"]) for key, prop in schema["properties"].items()},
            required_properties=list(schema["required"]),
            additional_properties=False,
        )
        tools.append(Tool(name=name, description=_TOOLS[name].spec["description"], execute_func=executor(name),
                          parameters=parameters))
    return tools
