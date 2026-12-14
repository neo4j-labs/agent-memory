"""Deterministic stand-in models for tests and examples. Never use them in production.

Every write stage and `learn()` need an LLM, and every vector leg needs an embedder. The two
classes here stand in for both, with no key, no network and no server, so a test, a notebook or
a tutorial runs without a model:

    from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding

    embedding = scripted_embedding()          # MemoryConfig(embedding=embedding)
    embedder = ScriptedEmbedder()
    llm = ScriptedLLM(
        entities={"Northwind Labs": ("organization", "The user's employer")},
        slots=[(r"on the (\\w+) plan", "Northwind Labs", "database plan")],
    )

This module is not imported by `neo4j_agent_memory`; it loads only when imported by name.
Importing it loads neo4j-graphrag, and with it neo4j, numpy and pandas. Both
classes subclass neo4j-graphrag's interfaces (`Embedder` with only `embed_query`, as
`OpenAIEmbeddings` has; `LLMInterfaceV2` returning `LLMResponse` with structured output), so the
library takes the path it takes with a provider's class. They are deterministic: the same input
gives the same vector and the same reply in every process (no salted `hash()`, no clock, no
randomness).

`ScriptedEmbedder` is a bag of words. Each word of the text (lower-cased runs of letters and
digits) adds 1 or -1, by a BLAKE2b hash of the word, at a position the same hash gives; the
vector is scaled to length 1, and a text with no word gives the first axis. Texts that share
words are near each other, so the order of a search means something, but it is not a model's.

`ScriptedLLM` answers by the name of the output model a stage asks for
(`response_format.__name__`), from a default table that covers every structured output a write
stage asks for. `replies` adds or replaces entries: a function given what the stage sent (a list
of message dicts, or one prompt string) that returns the reply's JSON text. An output model with
no entry (the ontology path of `extract.schema`, which asks for text) raises `LookupError` naming
it, and the stage records that as a failed window.

What a real model infers, the stand-in is taught, in its constructor:

- `entities` maps a name to `(type, description)`: the names extraction finds. Give types among
  `extract.entity_types`.
- `relations` lists `(source, verb pattern, target, TYPE)`: a relation extraction finds when one
  message names both ends and matches the pattern.
- `slots` lists `(pattern, subject, predicate)`: a value that holds one value at a time, read from
  a message by a pattern whose last group is the value. Distillation writes it as a fact;
  reconciliation reads a changed value as one statement superseding the other.

Every other result comes from the rules below, which read only the prompt's text. With a real
model, every result is the model's own reading. The default replies:

- `Distilled`, `DistilledV3` (distill): for each TARGET message, in order, a kind item when one rule
  matches, the first that does: "from now on", "please always" or "please never" give an
  instruction ("The user asked: ..."); "we decided", "I decided", "we chose" or "I chose" a decision
  ("The user decided: ..."); "I prefer", "we prefer", "I'd rather" or "I would rather" a preference
  ("The user prefers: ..."). Then, independently, a fact for the first slot whose pattern matches
  the message (the value of its last match), with the slot's subject and predicate and the text
  "<subject>: <predicate> is <value>." A message with neither gives the fact "The user said: ...".
  For `DistilledV3`, `about_speaker` is true except for a fact whose subject is not "the user".
- `Extracted` (extract): every taught entity a TARGET message names (as a whole word, ignoring case),
  once, at its first appearance, and every taught relation whose two ends and verb pattern appear
  in one TARGET message. Nothing else.
- `Judgement` (resolve's judge): "yes" with confidence 0.9 when one entry's name contains the
  other's, ignoring case; otherwise "no" with 0.9; "no" with 0.5 when two names cannot be read.
- `Reconciled` (reconcile): for each pair, "supersedes" (0.95) when a slot gives both statements a
  value and the values differ, ignoring case; otherwise "compatible" (0.9).
- `Summary` (summarize): "The user discussed: " and the first sentence of each TARGET message,
  joined by "; " and cut to 600 characters; for a summary of summaries, the last three lines.
- `Judged` (outcome): "succeeded" (0.9) when the record holds "fixed", "resolved", "works" or
  "thanks"; otherwise "cannot_tell" (0.5).
- `CriteriaJudgement` (outcome of a run with criteria): a criterion is met when each of its words of
  four letters or more appears in the rest of the record; the score is the share met, and the
  value "success" (all), "failure" (none), "partial" or, with no criteria, "cannot_tell" (0.5).
- `Learned` (learn and the skills stage): one step per distinct tool with a successful call in a run
  not marked failed, in order of first call, citing every such call; a single "answer" step when
  there is none; one success criterion; the skill's name and intent from the first run's task, cut
  before " for ", " on " or " in "; no rules and no decisions.
- `CommunitySummary`, `CommunitySummaryV1` (community summaries): a title from the first organization
  or object listed ("<name> and related work") and a summary naming up to five members.

Every reply validates against the output model the stage asked for, so the library takes the path
it takes with a real model's valid reply. Each call's usage is a fixed 100 input and 20 output
tokens.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import re
from typing import Any, Callable, Iterable, Mapping

from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm.base import LLMInterfaceV2
from neo4j_graphrag.llm.types import LLMResponse, LLMUsage

from neo4j_agent_memory.config import EmbeddingConfig

__all__ = ["ScriptedEmbedder", "ScriptedLLM", "scripted_embedding"]

_DIMENSIONS = 256
_WORD = re.compile(r"[a-z0-9]+")
_INDENT = "    "  # a stored text's continuation lines in a prompt (neo4j_agent_memory._quote.INDENT)
_CUT_MARK = " […]"

_TARGET = re.compile(r"^\[(\d+)\] TARGET (?:\S+ \(\w+\)|undated) (\S+): (.*)$")
_INSTRUCTION = re.compile(r"\b(from now on|please always|please never)\b", re.I)
_DECISION = re.compile(r"\b(we decided|i decided|we chose|i chose)\b", re.I)
_PREFERENCE = re.compile(r"\b(i prefer|we prefer|i'd rather|i would rather)\b", re.I)
_NAME_LINE = re.compile(r"^Name: (.*)$", re.M)
_QUOTED = re.compile(r'"([^"]+)"')
_EARLIER = re.compile(r"^\[(\d+)\] EARLIER \S+ \w+(?: \([^)]*\))?: (.*)$")
_LATER = re.compile(r"^\s+LATER \S+ \w+(?: \([^)]*\))?: (.*)$")
_ABOUT = re.compile(r" \(about [^)]*\)$")
_CONFIRMED = re.compile(r"\b(fixed|resolved|works|thanks)\b", re.I)
_CRITERION = re.compile(r"^(\d+)\. (.*)$")
_LONG_WORD = re.compile(r"[a-z]{4,}")
_RUN = re.compile(r"^Run (\d+) \((succeeded|failed|not recorded|failed, as judged by a model)\)$")
_TASK = re.compile(r"^Task: (.*)$", re.M)
_STEP = re.compile(r"^Step (\d+)\.(\d+)\b")
_CALL = re.compile(r"^Call (\d+)\.(\d+)\.(\d+): (\S+) status (\S+)$")
_MEMBER = re.compile(r"^- (.+?) \(([a-z][a-z _-]*)(?:, also called [^)]*)?\)(?::|$)")
_ITEM_FIELDS = ("kind", "message", "text", "subject", "predicate", "object", "denial", "event_date", "category",
                "chosen", "alternatives", "reason")


# --- Reading a prompt ------------------------------------------------------------------------


def _last(input: Any) -> str:
    """The text of the last message sent, or the whole prompt when one string is sent."""
    return input if isinstance(input, str) else str(input[-1]["content"])


def _targets(text: str) -> list[tuple[int, str, str]]:
    """(number, role, text) of every TARGET message of a window, its continuation lines (indented)
    joined to it with one space."""
    out: list[tuple[int, str, str]] = []
    current: list[Any] | None = None
    for line in text.splitlines():
        match = _TARGET.match(line)
        if match:
            current = [int(match[1]), match[2], match[3]]
            out.append(current)  # type: ignore[arg-type]
        elif current is not None and line.startswith(_INDENT):
            current[2] = f"{current[2]} {line[len(_INDENT):]}".strip()
        else:
            current = None
    return [(n, role, body) for n, role, body in out]


def _compile(pattern: str, argument: str, what: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.I)
    except re.error as error:
        raise ValueError(f"{argument}: bad {what} {pattern!r}: {error}") from None


class _Slot:
    def __init__(self, pattern: str, subject: str, predicate: str) -> None:
        self.pattern = _compile(pattern, "slots", "pattern")
        if self.pattern.groups < 1:
            raise ValueError(f"slots: the pattern {pattern!r} has no group: its last group is the value")
        self.subject = subject
        self.predicate = predicate
        self.fact = re.compile(rf"^{re.escape(subject)}: {re.escape(predicate)} is (.+?)\.?$", re.I)

    def value(self, text: str) -> str | None:
        """The value of the last match in `text`, or None."""
        matches = list(self.pattern.finditer(text))
        if not matches or not matches[-1].lastindex:
            return None
        value = matches[-1].group(matches[-1].lastindex)
        return value.strip() if value and value.strip() else None

    def text(self, value: str) -> str:
        subject = self.subject[:1].upper() + self.subject[1:]
        return f"{subject}: {self.predicate} is {value}."

    def read(self, statement: str) -> str | None:
        """The value a statement gives this slot: from the text the stand-in writes for it, or by
        the slot's own pattern."""
        statement = statement.strip()
        if statement.endswith(_CUT_MARK):
            statement = statement[: -len(_CUT_MARK)]
        match = self.fact.match(statement)
        return match[1].strip() if match else self.value(statement)


class _Teaching:
    def __init__(self, entities: Mapping[str, tuple[str, str | None]], relations: list[tuple[str, re.Pattern[str], str, str]],
                 slots: list[_Slot]) -> None:
        self.entities = entities
        self.relations = relations
        self.slots = slots


def _item(kind: str, message: int, text: str, **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"kind": kind, "message": message, "text": text, "subject": None, "predicate": None,
                            "object": None, "denial": False, "event_date": None, "category": None, "chosen": None,
                            "alternatives": [], "reason": None}
    base.update(fields)
    return {name: base[name] for name in _ITEM_FIELDS}


# --- The default replies -----------------------------------------------------------------------


def _distilled_items(input: Any, teach: _Teaching) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for n, _, body in _targets(_last(input)):
        found = False
        if _INSTRUCTION.search(body):
            items.append(_item("instruction", n, f"The user asked: {body}", category="assistant"))
            found = True
        elif _DECISION.search(body):
            items.append(_item("decision", n, f"The user decided: {body}", chosen=body))
            found = True
        elif _PREFERENCE.search(body):
            items.append(_item("preference", n, f"The user prefers: {body}", category="general"))
            found = True
        for slot in teach.slots:
            value = slot.value(body)
            if value is not None:
                items.append(_item("fact", n, slot.text(value), subject=slot.subject, predicate=slot.predicate,
                                   object=value))
                found = True
                break
        if not found:
            items.append(_item("fact", n, f"The user said: {body}", subject="the user", predicate="said", object=body))
    return items


def _reply_distilled(input: Any, teach: _Teaching) -> str:
    return json.dumps({"items": _distilled_items(input, teach)})


def _reply_distilled_v3(input: Any, teach: _Teaching) -> str:
    items = _distilled_items(input, teach)
    for item in items:
        item["about_speaker"] = item["kind"] != "fact" or str(item["subject"]).lower() == "the user"
    return json.dumps({"items": items})


def _named(name: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I) is not None


def _reply_extracted(input: Any, teach: _Teaching) -> str:
    entities: list[dict[str, Any]] = []
    listed: set[str] = set()
    relations: list[dict[str, str]] = []
    related: set[tuple[str, str, str]] = set()
    for _, _, body in _targets(_last(input)):
        for name, (kind, description) in teach.entities.items():
            if name not in listed and _named(name, body):
                listed.add(name)
                entities.append({"name": name, "type": kind, "description": description})
        for source, verb, target, kind in teach.relations:
            key = (source, target, kind)
            if key not in related and _named(source, body) and _named(target, body) and verb.search(body):
                related.add(key)
                relations.append({"source": source, "target": target, "type": kind})
    return json.dumps({"entities": entities, "relations": relations})


def _unquoted(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in "\"'":
        name = name[1:-1].strip()
    return name


def _reply_judgement(input: Any, teach: _Teaching) -> str:
    text = _last(input)
    names = [_unquoted(n) for n in _NAME_LINE.findall(text)][:2]
    if len(names) < 2:
        names = [_unquoted(n) for n in _QUOTED.findall(text)][:2]
    if len(names) < 2 or not all(names):
        return json.dumps({"same": "no", "confidence": 0.5})
    a, b = names[0].lower(), names[1].lower()
    return json.dumps({"same": "yes" if a in b or b in a else "no", "confidence": 0.9})


def _pairs(text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        earlier = _EARLIER.match(line)
        if earlier is None or i + 1 >= len(lines):
            continue
        later = _LATER.match(lines[i + 1])
        if later is not None:
            out.append((int(earlier[1]), _ABOUT.sub("", earlier[2]), _ABOUT.sub("", later[1])))
    return out


def _reply_reconciled(input: Any, teach: _Teaching) -> str:
    decisions = []
    for n, earlier, later in _pairs(_last(input)):
        decision = {"pair": n, "relation": "compatible", "confidence": 0.9, "reason": "No taught slot changes between them."}
        for slot in teach.slots:
            a, b = slot.read(earlier), slot.read(later)
            if a is not None and b is not None and a.lower() != b.lower():
                decision = {"pair": n, "relation": "supersedes", "confidence": 0.95,
                            "reason": f"The {slot.predicate} changed from {a} to {b}."}
                break
        decisions.append(decision)
    return json.dumps({"decisions": decisions})


def _reply_summary(input: Any, teach: _Teaching) -> str:
    text = _last(input)
    parts = [body.split(". ")[0].rstrip(".") for _, _, body in _targets(text)]
    if not parts:
        parts = [line.strip() for line in text.splitlines() if line.strip()][-3:]
    summary = ("The user discussed: " + "; ".join(parts))[:600].rstrip(".") + "."
    return json.dumps({"summary": summary})


def _reply_judged(input: Any, teach: _Teaching) -> str:
    if _CONFIRMED.search(_last(input)):
        return json.dumps({"verdict": "succeeded", "score": 0.9, "reason": "The record contains a confirmation."})
    return json.dumps({"verdict": "cannot_tell", "score": 0.5, "reason": "No confirmation in the record."})


def _criteria(text: str) -> tuple[list[str], str]:
    """The numbered criteria after the [CRITERIA] line, and the rest of the record."""
    lines = text.splitlines()
    criteria: list[str] = []
    rest: list[str] = []
    inside = False
    for line in lines:
        if line == "[CRITERIA]":
            inside = True
            continue
        if inside and line.startswith("["):
            inside = False
        if inside:
            match = _CRITERION.match(line)
            if match:
                criteria.append(match[2])
            continue
        rest.append(line)
    return criteria, "\n".join(rest).lower()


def _reply_criteria(input: Any, teach: _Teaching) -> str:
    criteria, evidence = _criteria(_last(input))
    results = []
    for i, criterion in enumerate(criteria, 1):
        missing = [w for w in _LONG_WORD.findall(criterion.lower()) if w not in evidence]
        results.append({"index": i, "met": not missing,
                        "note": "every word found" if not missing else f"missing: {missing[0]}"})
    met = sum(1 for r in results if r["met"])
    if not results:
        value, score = "cannot_tell", 0.5
    else:
        score = met / len(results)
        value = "success" if met == len(results) else "failure" if met == 0 else "partial"
    return json.dumps({"value": value, "score": float(score), "rationale": f"{met} of {len(results)} criteria met.",
                       "criteria": results})


def _reply_learned(input: Any, teach: _Teaching) -> str:
    text = _last(input)
    failed: set[int] = set()
    calls: list[tuple[str, int, str, str]] = []  # (ref, run, tool, status)
    steps: list[tuple[str, int]] = []
    for line in text.splitlines():
        run = _RUN.match(line)
        if run and run[2] != "succeeded" and run[2] != "not recorded":
            failed.add(int(run[1]))
        call = _CALL.match(line)
        if call:
            calls.append((f"{call[1]}.{call[2]}.{call[3]}", int(call[1]), call[4], call[5]))
            continue
        step = _STEP.match(line)
        if step:
            steps.append((f"{step[1]}.{step[2]}", int(step[1])))
    order: list[str] = []
    sources: dict[str, list[str]] = {}
    for ref, run, tool, status in calls:
        if status != "success" or run in failed:
            continue
        if tool not in sources:
            order.append(tool)
            sources[tool] = []
        sources[tool].append(ref)
    learned_steps = [{"name": f"call {tool}", "description": f"Call {tool} and read its result before going on.",
                      "why": None, "tool": tool, "done_when": None, "sources": sources[tool]} for tool in order]
    if not learned_steps:
        refs = [ref for ref, run, *_ in calls if run not in failed] + [ref for ref, run in steps if run not in failed]
        refs = refs or [ref for ref, *_ in calls] + [ref for ref, _ in steps] or ["1.1"]
        learned_steps = [{"name": "answer", "description": "Answer from what the records show.", "why": None,
                          "tool": None, "done_when": None, "sources": [refs[0]]}]
    task = (_TASK.findall(text) or ["answer a question"])[0]
    intent = re.split(r" (?:for|on|in) ", task, maxsplit=1)[0].replace("'", "").lower().strip() or "answer a question"
    words = intent.split()
    topics = [w for w in words if re.fullmatch(r"[a-z]{4,}", w)][:3] or ["general"]
    skill = {"name": "-".join(words), "description": f"How to {intent}.", "intent": intent, "topics": topics,
             "steps": learned_steps,
             "components": [{"kind": "success_criteria", "content": "The task is done.",
                             "sources": [learned_steps[0]["sources"][0]]}]}
    return json.dumps({"skill": skill, "rules": [], "decisions": []})


def _members(text: str) -> list[tuple[str, str]]:
    members: list[tuple[str, str]] = []
    inside = False
    for line in text.splitlines():
        if line.startswith("ENTITIES"):
            inside = True
            continue
        if inside and not line.startswith(("- ", _INDENT)):
            break
        match = _MEMBER.match(line) if inside else None
        if match:
            members.append((match[1], match[2]))
    return members


def _reply_community(input: Any, teach: _Teaching) -> str:
    members = _members(_last(input))
    if members:
        lead = next((name for name, kind in members if kind in ("organization", "object")), members[0][0])
        names = ", ".join(name for name, _ in members[:5])
    else:
        lead, names = "a group of entities", "a group of entities"
    title = " ".join(f"{lead} and related work".split()[:8])
    return json.dumps({"title": title, "summary": f"This group connects {names}. It is a stand-in summary."})


_REPLIES: dict[str, Callable[[Any, _Teaching], str]] = {
    "Distilled": _reply_distilled,
    "DistilledV3": _reply_distilled_v3,
    "Extracted": _reply_extracted,
    "Judgement": _reply_judgement,
    "Reconciled": _reply_reconciled,
    "Summary": _reply_summary,
    "Judged": _reply_judged,
    "CriteriaJudgement": _reply_criteria,
    "Learned": _reply_learned,
    "CommunitySummary": _reply_community,
    "CommunitySummaryV1": _reply_community,
}


# --- The public classes --------------------------------------------------------------------


def scripted_embedding(dimensions: int = _DIMENSIONS) -> EmbeddingConfig:
    """The `EmbeddingConfig` that goes with `ScriptedEmbedder(dimensions)`: model "scripted-embedder"."""
    return EmbeddingConfig(model="scripted-embedder", dimensions=dimensions)


class ScriptedEmbedder(Embedder):
    """A deterministic bag-of-words embedder (see the module's docstring). `calls` counts the texts
    embedded."""

    def __init__(self, dimensions: int = _DIMENSIONS) -> None:
        super().__init__()
        if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions < 1:
            raise ValueError(f"dimensions must be a positive integer, got {dimensions!r}")
        self.dimensions = dimensions
        self.calls = 0

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        self.calls += 1
        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0], norm = 1.0, 1.0
        return [v / norm for v in vector]


def _strings(value: Any, size: int, argument: str, optional_last: bool = False) -> tuple[Any, ...]:
    if not isinstance(value, tuple | list) or len(value) != size:
        raise TypeError(f"{argument}: expected a {size}-tuple, got {value!r}")
    for i, part in enumerate(value):
        if not isinstance(part, str) and not (optional_last and i == size - 1 and part is None):
            raise TypeError(f"{argument}: expected strings{' (the last may be None)' if optional_last else ''}, got {value!r}")
    return tuple(value)


class ScriptedLLM(LLMInterfaceV2):
    """A scripted chat model that answers each write stage by the output model it asks for (see the
    module's docstring for the default replies and what `entities`, `relations` and `slots` teach).

    `replies` maps an output model's name to a function given what the stage sent (a list of
    message dicts, or one prompt string) that returns the reply's JSON text; it adds to or replaces
    the defaults. `calls` counts the calls made per output model's name ("text" for a call with no
    output model), and `last_prompt(name)` returns a copy of what the last call for it sent.

    A call for an output model with no entry raises `LookupError`: extraction with
    `extract.schema` set asks for plain text, so it needs `replies={"text": ...}`. A slot pattern
    with no group, or a pattern that does not compile, raises `ValueError` naming the argument.
    """

    supports_structured_output = True

    def __init__(
        self,
        replies: Mapping[str, Callable[[Any], str]] | None = None,
        *,
        entities: Mapping[str, tuple[str, str | None]] | None = None,
        relations: Iterable[tuple[str, str, str, str]] | None = None,
        slots: Iterable[tuple[str, str, str]] | None = None,
        model_name: str = "scripted-llm",
    ) -> None:
        super().__init__(model_name=model_name)
        taught_entities: dict[str, tuple[str, str | None]] = {}
        for name, value in dict(entities or {}).items():
            if not isinstance(name, str) or not name.strip():
                raise TypeError(f"entities: a name must be a non-empty string, got {name!r}")
            kind, description = _strings(value, 2, f"entities[{name!r}]", optional_last=True)
            taught_entities[name] = (kind, description)
        taught_relations = []
        for relation in relations or ():
            source, verb, target, kind = _strings(relation, 4, "relations")
            taught_relations.append((source, _compile(verb, "relations", "verb pattern"), target, kind))
        taught_slots = [_Slot(*_strings(slot, 3, "slots")) for slot in slots or ()]
        teach = _Teaching(taught_entities, taught_relations, taught_slots)
        self._replies: dict[str, Callable[[Any], str]] = {
            name: (lambda input, reply=reply: reply(input, teach)) for name, reply in _REPLIES.items()}
        for name, reply in dict(replies or {}).items():
            if not callable(reply):
                raise TypeError(f"replies[{name!r}] must be callable, got {type(reply).__name__}")
            self._replies[name] = reply
        self.calls: collections.Counter[str] = collections.Counter()
        self._prompts: dict[str, Any] = {}

    def last_prompt(self, name: str) -> list[dict[str, str]] | str | None:
        """A copy of what the last call for the output model `name` sent, or None if none was made."""
        return copy.deepcopy(self._prompts.get(name))

    def invoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> LLMResponse:
        name = getattr(response_format, "__name__", None) or "text"
        self.calls[name] += 1
        self._prompts[name] = copy.deepcopy(input)
        reply = self._replies.get(name)
        if reply is None:
            raise LookupError(f"the scripted LLM has no reply for {name!r}: pass one in replies={{{name!r}: ...}}")
        return LLMResponse(content=reply(input), usage=LLMUsage(request_tokens=100, response_tokens=20, total_tokens=120))

    async def ainvoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> LLMResponse:
        return self.invoke(input, response_format=response_format, **kwargs)
