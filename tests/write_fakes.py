"""Fake models for the write path's tests. No real model is ever called."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

TARGET_LINE = re.compile(r"^\[(\d+)\] TARGET \S+ \(\w+\) (\w+): (.*)$", re.M)


@dataclass
class Usage:
    request_tokens: int | None
    response_tokens: int | None


@dataclass
class Reply:
    content: str
    usage: Usage | None = None


def rendered(messages: list[dict[str, str]] | str) -> str:
    """The window text a stage sent (its last message, after the 'Messages:' line). A
    string is a whole prompt, as neo4j-graphrag's extractor sends one: the text after
    its last 'Messages:' line."""
    if isinstance(messages, str):
        return messages.rsplit("Messages:\n\n", 1)[-1]
    return messages[-1]["content"].split("\n\n", 1)[1] if "\n\n" in messages[-1]["content"] else messages[-1]["content"]


def targets(text: str) -> list[tuple[int, str, str]]:
    """(number, role, shown text) of every TARGET line."""
    return [(int(n), role, body) for n, role, body in TARGET_LINE.findall(text)]


def probe_notes(text: str, prefix: str = "noted") -> str:
    """A probe reply with one note per target: '<prefix>: <first five words>'."""
    notes = [{"target": n, "note": f"{prefix}: {' '.join(body.split()[:5])}"} for n, _, body in targets(text)]
    return json.dumps({"notes": notes})


class ScriptedLLM:
    """The neo4j-graphrag LLM shape: `model_name`, `model_params`,
    `supports_structured_output` and `ainvoke(messages, response_format=...)`.

    `answer(window_text)` gives the reply's content. `fail(window_text)` returning
    True makes that call raise. `delay(window_text)` gives seconds to sleep first.
    `by_format` maps an output model's name to an answer for that stage's calls,
    given the call's whole last message (the judge's entries, say)."""

    supports_structured_output = True

    def __init__(
        self,
        answer: Callable[[str], str] = probe_notes,
        *,
        model_name: str = "fake-model",
        model_params: dict[str, Any] | None = None,
        fail: Callable[[str], bool] | None = None,
        delay: Callable[[str], float] | None = None,
        usage: tuple[int, int] | None = (100, 20),
        by_format: dict[str, Callable[[str], str]] | None = None,
    ) -> None:
        self.answer = answer
        self.model_name = model_name
        self.model_params = model_params if model_params is not None else {}
        self.fail = fail
        self.delay = delay
        self.usage = usage
        self.by_format = dict(by_format or {})
        self.calls: list[Any] = []
        self.formats: list[Any] = []
        self.started: list[float] = []

    @property
    def windows(self) -> list[str]:
        """The window text of every call, in the order the calls were made."""
        return [rendered(call) for call in self.calls]

    def of(self, output: str) -> list[Any]:
        """The calls made for one output model, by its name."""
        return [call for call, f in zip(self.calls, self.formats) if getattr(f, "__name__", None) == output]

    async def ainvoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> Reply:
        self.calls.append(input)
        self.formats.append(response_format)
        self.started.append(asyncio.get_running_loop().time())
        text = rendered(input)
        if self.delay is not None:
            await asyncio.sleep(self.delay(text))
        if self.fail is not None and self.fail(text):
            raise RuntimeError("scripted failure")
        usage = Usage(*self.usage) if self.usage is not None else None
        special = self.by_format.get(getattr(response_format, "__name__", ""))
        if special is not None:
            return Reply(special(input[-1]["content"] if isinstance(input, list) else input), usage)
        return Reply(self.answer(text), usage)


# --- Statement distillation --------------------------------------------------------------


def item(kind: str, message: int, text: str, **fields: Any) -> dict[str, Any]:
    """One `DistilledItem` as a model would return it: every field present, nulls where unset."""
    base = {"kind": kind, "message": message, "text": text, "subject": None, "predicate": None, "object": None,
            "denial": False, "event_date": None, "category": None, "chosen": None, "alternatives": [], "reason": None}
    return {**base, **fields}


def said(n: int, body: str) -> dict[str, Any]:
    """The fake distiller's item for one target: a fact that depends on the target's text only."""
    return item("fact", n, f"The user said: {body}", subject="the user", predicate="said", object=body)


def distill_reply(text: str) -> str:
    """One fact per TARGET line, from that line's text alone, so the statements a message
    yields do not depend on which window it was in."""
    return json.dumps({"items": [said(n, body) for n, _, body in targets(text)]})


def items_reply(*items: dict[str, Any]) -> Callable[[str], str]:
    return lambda text: json.dumps({"items": list(items)})


# --- Entity and relation extraction ----------------------------------------------------------


def ent(name: str, type: str = "person", description: str | None = None) -> dict[str, Any]:
    """One `ExtractedEntity` as a model would return it."""
    return {"name": name, "type": type, "description": description}


def rel(source: str, target: str, type: str) -> dict[str, str]:
    """One `ExtractedRelation`."""
    return {"source": source, "target": target, "type": type}


def extract_reply(entities: Any = (), relations: Any = ()) -> Callable[[str], str]:
    return lambda text: json.dumps({"entities": list(entities), "relations": list(relations)})


def node(id: str, label: str, **properties: Any) -> dict[str, Any]:
    """One node of neo4j-graphrag's JSON graph format."""
    return {"id": id, "label": label, "properties": properties}


def edge(start: str, end: str, type: str, **properties: Any) -> dict[str, Any]:
    return {"type": type, "start_node_id": start, "end_node_id": end, "properties": properties}


def graph_reply(nodes: Any = (), relationships: Any = ()) -> Callable[[str], str]:
    """A reply in neo4j-graphrag's JSON format, as text (its default, unstructured mode)."""
    return lambda text: json.dumps({"nodes": list(nodes), "relationships": list(relationships)})


def judge_reply(same: str, confidence: float) -> Callable[[str], str]:
    return lambda text: json.dumps({"same": same, "confidence": confidence})


# --- Procedural memory: learn ------------------------------------------------------------------

CALL_LINE = re.compile(r"^Call (\d+)\.(\d+)\.(\d+): (\S+) status (\S+)$", re.M)
RUN_LINE = re.compile(r"^Run (\d+) \((succeeded|failed|not recorded)\)$", re.M)


def rendered_calls(text: str) -> list[dict[str, Any]]:
    """Every call the rendered records show: its ref, run, tool, status and result text."""
    out = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = CALL_LINE.match(line)
        if not m:
            continue
        result = ""
        for follow in lines[i + 1:i + 3]:
            if follow.startswith("  result: "):
                result = follow[len("  result: "):]
        out.append({"ref": f"{m[1]}.{m[2]}.{m[3]}", "run": int(m[1]), "tool": m[4], "status": m[5], "result": result})
    return out


def learned(skill: dict[str, Any] | None = None, rules: Any = (), decisions: Any = ()) -> str:
    return json.dumps({"skill": skill, "rules": list(rules), "decisions": list(decisions)})


def step_(name: str, sources: list[str], tool: str | None = None, description: str | None = None) -> dict[str, Any]:
    return {"name": name, "description": description or f"Do {name}.", "why": None, "tool": tool, "done_when": None,
            "sources": sources}


def skill_(name: str, steps: list[dict[str, Any]], components: Any = (), topics: Any = ("general",)) -> dict[str, Any]:
    return {"name": name, "description": f"How to {name.replace('-', ' ')}.", "intent": name.replace("-", " "),
            "topics": list(topics), "steps": steps, "components": list(components)}


POLICY_LINE = re.compile(r"^Policy P1\n  (.+)$", re.M)


def learn_reply(text: str, *, rules: bool = True, decisions: bool = True) -> str:
    """A well-behaved learn reply from the rendered records alone: one step per distinct
    tool in order of first call, a success criterion, an anti-pattern from a failed run,
    a rule copied from the first line of policy text P1 when one is shown (its first 60
    characters, cut at a word), and one decision per run's first call."""
    calls = rendered_calls(text)
    failed = {int(n) for n, word in RUN_LINE.findall(text) if word == "failed"}
    ok = [c for c in calls if c["run"] not in failed]
    steps, seen = [], set()
    for call in ok:
        if call["tool"] not in seen:
            seen.add(call["tool"])
            steps.append(step_(f"use {call['tool']}", [call["ref"]], call["tool"]))
    first = (ok or calls or [{"ref": "1.1", "tool": None, "result": ""}])[0]
    if not steps:
        steps = [step_("answer", ["1.1"])]
    components = [{"kind": "success_criteria", "content": "The task is done.", "sources": [steps[0]["sources"][0]]}]
    bad = [c for c in calls if c["run"] in failed]
    if bad:
        components.append({"kind": "anti_pattern", "content": f"Do not misuse {bad[0]['tool']}.", "sources": [bad[0]["ref"]]})
    name = "use-" + (first["tool"] or "nothing").replace("_", "-")
    out_rules = []
    policy = POLICY_LINE.search(text)  # ADR 0103: rules come only from the policy texts
    if rules and policy and len(policy.group(1)) >= 20:
        line = policy.group(1)
        cut = line if len(line) <= 60 else line[:60].rsplit(" ", 1)[0]
        out_rules.append({"text": cut.strip(), "topic": "general", "source": "P1"})
    out_decisions = []
    if decisions:
        runs: dict[int, dict[str, Any]] = {}
        for call in ok:
            runs.setdefault(call["run"], call)
        for run, call in sorted(runs.items()):
            out_decisions.append({"run": run, "source": call["ref"], "text": f"Chose to call {call['tool']}.",
                                  "chosen": call["tool"], "alternatives": ["not calling it"], "reason": None,
                                  "based_on": [call["ref"]], "rules": [r["text"] for r in out_rules], "outcome": None})
    return learned(skill_(name, steps, components), out_rules, out_decisions)


class LearnLLM(ScriptedLLM):
    """A ScriptedLLM whose answer sees the whole request: `answer(system, records)`."""

    def __init__(self, answer: Callable[[str, str], str] | None = None, **kwargs: Any) -> None:
        self.learn_answer = answer or (lambda system, records: learn_reply(
            records, rules="Also return \"rules\"" in system, decisions="Also return \"decisions\"" in system))
        super().__init__(lambda text: "", **kwargs)

    async def ainvoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> Reply:
        self.calls.append(input)
        self.formats.append(response_format)
        self.started.append(asyncio.get_running_loop().time())
        records = input[-1]["content"]
        if self.delay is not None:
            await asyncio.sleep(self.delay(records))
        if self.fail is not None and self.fail(records):
            raise RuntimeError("scripted failure")
        return Reply(self.learn_answer(input[0]["content"], records), Usage(*self.usage) if self.usage else None)


# --- Models and embedders that fail as scripted (the failure policy, ADR 0235) --------------------


def mentions(marker: str) -> Callable[[str], bool]:
    """Whether a window's text has `marker` in one of its TARGET lines."""
    return lambda text: any(marker in body for _, _, body in targets(text))


def by_marker(errors: dict[str, Callable[[], BaseException]]) -> Callable[[str], BaseException | None]:
    """A `FailingLLM.error`: the error of the first marker a window's targets mention, or None."""
    def error(text: str) -> BaseException | None:
        for marker, make in errors.items():
            if mentions(marker)(text):
                return make()
        return None

    return error


class FailingLLM(ScriptedLLM):
    """A ScriptedLLM whose `error(window_text)` gives the exception a call raises, or None."""

    def __init__(self, *args: Any, error: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.error = error

    async def ainvoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> Any:
        failure = self.error(rendered(input)) if self.error is not None else None
        if failure is not None:
            self.calls.append(input)
            self.formats.append(response_format)
            raise failure
        return await super().ainvoke(input, response_format=response_format, **kwargs)


class RefusingEmbedder:
    """An embedder whose `refuse(text)` gives the exception an embedding raises, or None."""

    def __init__(self, refuse: Callable[[str], BaseException | None] | None = None) -> None:
        self.refuse = refuse
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        from conftest import DIM, axis

        self.calls.append(text)
        failure = self.refuse(text) if self.refuse is not None else None
        if failure is not None:
            raise failure
        return axis(len(text) % DIM, tilt=0.3)


# --- The evidence records (ADR 0235) ---------------------------------------------------------------


def _evidence_call(call: Any) -> bool:
    return (isinstance(call, list) and len(call) == 2 and call[0] == "write_batch" and len(call[1]) > 0
            and all(str(dict(op[1]).get("id", "")).startswith("evidence:") for op in call[1]))


def _evidence_node(node: Any) -> bool:
    return (isinstance(node, dict) and "PipelineMeta" in node.get("labels", ())
            and str(node.get("props", {}).get("id", "")).startswith("evidence:"))


def calls_without_evidence(calls: list[Any]) -> list[Any]:
    """Recorded store calls without the evidence batches and whole-user forget-job lookups added
    since the older digest recordings those comparisons describe."""
    from neo4j_agent_memory import queries as Q

    if not isinstance(calls, list):
        raise TypeError(f"expected a list of recorded calls, got {type(calls).__name__}")
    return [call for call in calls if not _evidence_call(call)
            and not (call[0] == "read" and call[1] in (Q.FORGET_JOB, Q.FORGET_JOBS))]


def dump_without_evidence(dump: dict[str, Any]) -> dict[str, Any]:
    """A store dump (`test_off_means_unchanged.dump`) without the evidence records."""
    if not isinstance(dump, dict) or "nodes" not in dump:
        raise TypeError("expected a store dump with its nodes")
    return {**dump, "nodes": [n for n in dump["nodes"] if not _evidence_node(n)]}


async def store_without_evidence(store: Any) -> dict[str, Any]:
    """The store dumped without the evidence records, which a run served from the call cache does
    not write: for comparing such a run's store with the one that filled the cache."""
    from support.recording import dump

    return dump_without_evidence(await dump(store))
