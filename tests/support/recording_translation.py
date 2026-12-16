"""Translate committed compatibility recordings with the statement-change tables."""

from __future__ import annotations

import json
from typing import Any, Callable

from neo4j_agent_memory import keys, queries as Q
from support.recording_flush import _BATCH, _recorded_call, _share_flush_discovery
from support.recording_forget import erasure_calls, outcome_admission, write_guard
from support.recording_statements import (
    add_erasure_guards,
    _OVERFETCH_STATEMENTS,
    _UNRECORDED,
    RECORDING_ADDED,
    RECORDING_AFTER,
    RECORDING_BEFORE,
    RECORDING_CHANGED,
    RECORDING_STATEMENTS,
    RECORDING_STORE,
    HISTORICAL_STATEMENTS,
    LEGACY_RECORDING_FILES,
    Added,
    Placed,
    Replacement,
    StoredNode,
)
from support.recording_trace_outputs import trace_fulltext_outputs

_LEGACY_LEARN_PREFIX = "row" + "9/"


def _renamed_keys(recording: str, expected: Any) -> Any:
    """`expected` with the learn recording's earlier key names in their current form."""
    if recording != "learn_judged":
        return expected

    def rename(value: Any) -> Any:
        if isinstance(value, dict):
            return {"learn/" + key[len(_LEGACY_LEARN_PREFIX):] if key.startswith(_LEGACY_LEARN_PREFIX)
                    else key: rename(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rename(item) for item in value]
        return value

    return rename(expected)


def _map_lists(value: Any, on_list: Callable[[list[Any]], list[Any]]) -> Any:
    """`value` with each list in it, from the innermost out, replaced by `on_list` of its items."""
    if isinstance(value, dict):
        return {key: _map_lists(item, on_list) for key, item in value.items()}
    if isinstance(value, list):
        return on_list([_map_lists(item, on_list) for item in value])
    return value


def _changed(recording: str, expected: Any, variant: str) -> Any:
    """`expected` with every stored item a `RECORDING_CHANGED` entry of this recording names altered, each
    list that held one ordered again as the recordings order a dump (by its JSON)."""
    afters = [(c.before, json.loads(json.dumps(c.after, sort_keys=True))) for c in RECORDING_CHANGED
              if recording in c.recordings and c.variant in (None, variant)]

    def alter(items: list[Any]) -> list[Any]:
        out, changed = [], False
        for item in items:
            if recording in ("key_scope", "write_stages") and isinstance(item, dict) and item.get("type") == "SAME_AS":
                item_id = keys.derived_id("same_as", item["aid"], item["bid"])
                item = {**item, "props": {**item["props"], "itemId": item_id}}
            after = next((after for before, after in afters if item == before), None)
            changed = changed or after is not None
            out.append(item if after is None else after)
        return sorted(out, key=json.dumps) if changed else out

    return _map_lists(expected, alter)


def _replacements(recording: str) -> dict[str, Replacement]:
    assert recording in LEGACY_RECORDING_FILES or recording in ("default", "key_scope", "reasoning"), recording
    return {r.old: r for r in RECORDING_STATEMENTS if recording in r.recordings}


def _added(recording: str, expected: Any, at: tuple[str, ...]) -> Any:
    """`expected` with the calls (`RECORDING_ADDED`) and stored nodes (`RECORDING_STORE`) a change adds put in, by path:
    only the entries in the part of the recording passed (`at`)."""
    import copy

    expected = copy.deepcopy(expected)

    def target(path: tuple[str, ...]) -> list[Any]:
        node = expected
        for key in path[len(at):]:
            node = node[key]
        assert isinstance(node, list), path
        return node

    def here(entry: Added | StoredNode) -> bool:
        return entry.recording == recording and entry.path[:len(at)] == at

    for entry in sorted(filter(here, RECORDING_ADDED), key=lambda a: a.index, reverse=True):  # later first: indexes hold
        calls = target(entry.path)
        assert entry.index <= len(calls), entry
        calls.insert(entry.index, ["write_batch", [[cypher, dict(params)] for cypher, params in entry.call]])
    for node in filter(here, RECORDING_STORE):
        nodes = target(node.path)
        nodes.append({"labels": sorted(node.labels), "props": json.loads(json.dumps(node.props, sort_keys=True))})
        nodes.sort(key=json.dumps)  # as the recordings order a dump's nodes
    return expected


def translate(recording: str, expected: Any, at: tuple[str, ...] = ()) -> Any:
    """`expected` (a recording, or the part of one at `at`) with what a change adds put in (`RECORDING_ADDED`,
    `RECORDING_STORE`), the stored items it alters altered (`RECORDING_CHANGED`), what it sends before a recorded
    statement put before it (`RECORDING_BEFORE`), and every recorded call of a replaced statement changed
    to its replacement: `["read" | "write", cypher, params]` and, inside a `write_batch`,
    `[cypher, params]`. Nothing else changes."""
    table = _replacements(recording)
    expected = _renamed_keys(recording, expected)
    before = [b for b in RECORDING_BEFORE if recording in b.recordings]
    after = [a for a in RECORDING_AFTER if recording in a.recordings]
    occurrences: dict[int, int] = {}
    seen_statements: set[str] = set()

    def sent_before(placed: Placed, cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for b in before:
            if (b.placed is not placed or b.recorded != cypher or (b.when is not None and not b.when(params))
                    or seen_statements.intersection(b.unless_seen)):
                continue
            occurrence = occurrences.get(id(b), 0) + 1
            occurrences[id(b)] = occurrence
            if (b.first and occurrence != 1) or (b.occurrence is not None and occurrence != b.occurrence):
                continue
            out.append((b.statement, b.params(params)))
        return out

    def sent_after(cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [(a.statement, a.params(params)) for a in after if a.recorded == cypher and a.matches(params)]

    def rewritten(cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        r = table.get(cypher)
        replaced = [(cypher, params)] if r is None else [(new, {**r.rewrite(params, variant), **r.added}) for new in r.new]
        return [*sent_before(Placed.BATCHED, cypher, params), *replaced]

    def translate_calls(items: list[Any]) -> list[Any]:
        out: list[Any] = []
        seen_statements.clear()
        for item in items:
            call = _recorded_call(item)
            if call is None:
                out.append(item)
                continue
            tag, ops = call
            out.extend(["read", c, p] for cypher, params in ops for c, p in sent_before(Placed.READ, cypher, params))
            new = [op for cypher, params in ops for op in rewritten(cypher, params)]
            if tag == _BATCH and recording in LEGACY_RECORDING_FILES:
                out.extend(write_guard(new))
            out.extend([[tag, [[c, p] for c, p in new]]] if tag == _BATCH else [[tag, c, p] for c, p in new])
            if tag != _BATCH:
                out.extend(["read", c, p] for cypher, params in ops for c, p in sent_after(cypher, params))
            seen_statements.update(cypher for cypher, _ in ops)
        translated = _share_flush_discovery(out)
        return outcome_admission(translated) if recording == "outcome_v1" else translated

    if recording in ("default", "key_scope", "reasoning"):
        expected = _map_lists(expected, erasure_calls)
        add_erasure_guards(expected)
    added = _added(recording, expected, at)
    if isinstance(added, dict) and not at:
        translated = {}
        for variant, part in added.items():
            translated[variant] = _map_lists(_changed(recording, part, variant), translate_calls)
    else:
        variant = at[0] if at else ""
        translated = _map_lists(_changed(recording, added, variant), translate_calls)
    return trace_fulltext_outputs(recording, translated)


def _before_identity(op):
    """Undo just the two statement writes in the reconciliation digest."""
    cypher, params = op
    if cypher not in (Q.FACTS_WRITE, Q.PREFERENCES_WRITE):
        return op
    rows = []
    for row in params["statements"]:
        assert row["identifier"] and row["rev"]
        rows.append({k: v for k, v in row.items() if k not in ("identifier", "rev", "stamp")})
    return [old_statement(cypher), {**params, "statements": rows}]


def before_overfetch(calls: list[Any]) -> list[Any]:
    """Recorded store calls (`RecordingStore.calls`) with each of the six over-fetching reads in its
    earlier form: the old text, without `fetch`."""
    out = []
    for call in calls:
        if call[0] == "write_batch":
            call = [call[0], [_before_identity(op) for op in call[1]]]
        if call[0] == "read" and call[1] in _OVERFETCH_STATEMENTS:
            call = ["read", _OVERFETCH_STATEMENTS[call[1]], {k: v for k, v in call[2].items() if k != "fetch"}]
        out.append(call)
    return out


def old_statement(new: str) -> str:
    """The earlier statement sent where `new` is sent now."""
    return _UNRECORDED.get(new) or HISTORICAL_STATEMENTS[new]
