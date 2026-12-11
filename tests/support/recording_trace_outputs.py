"""Translate trace-fulltext result differences in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q


def _merged_trace_ids(vector: list[str], fulltext: list[str]) -> list[str]:
    """The two recorded legs merged as search interleaves them, each id once."""
    out: list[str] = []
    for rank in range(max((len(vector), len(fulltext)), default=0)):
        for ids in (vector, fulltext):
            if rank < len(ids) and ids[rank] not in out:
                out.append(ids[rank])
    return out


def _recorded_fulltext_ids(recording: str, key: str, vector: list[str]) -> list[str]:
    """The fulltext leg's ids in its own order, measured against the unchanged fixtures."""
    if recording == "outcome_v1":
        return [id_ for id_ in ("fixed-0000", "fixed-0013", "fixed-0005", "fixed-0010") if id_ in vector]
    ids = sorted(vector)
    if recording == "traces" and key.endswith(("/u1", "/u1-c1")):
        ids = [id_ for id_ in ids if id_ != "fixed-0040"]  # unrelated chore: no query word matches
    return ids


def _translate_trace_part(recording: str, key: str, part: dict[str, Any]) -> None:
    """One context or recall part: its new fulltext report and the merged ids of its step read."""
    calls = part.get("calls", [])
    steps = next((call for call in calls if call[0] == "read" and call[1] == Q.TRACES_STEPS), None)
    vector = list(steps[2]["ids"]) if steps is not None else []
    fulltext = _recorded_fulltext_ids(recording, key, vector)
    if steps is not None:
        steps[2]["ids"] = _merged_trace_ids(vector, fulltext)
    for leg in part.get("legs", []):
        if leg[:2] == ["trace", "fulltext"]:
            leg[2:] = ["ran", len(fulltext), None]


def _replace_recorded_trace(line: list[Any]) -> list[Any]:
    """booking!!!! (fixed-0004) takes the place booking!!! (fixed-0015) had in the traces fixture."""
    text = line[0].replace("Past run (succeeded): booking!!! ", "Past run (succeeded): booking!!!! ", 1)
    sources = [{"fixed-0015": "fixed-0004", "fixed-0016": "fixed-0005", "fixed-0018": "fixed-0007"}.get(id_, id_)
               for id_ in line[1]]
    return [text, sources, *line[2:]]


def _render_recorded_sections(part: dict[str, Any]) -> None:
    """Re-render a recording part after its trace lines changed, leaving every other line as held."""
    sections = []
    for _, lines in part["sections"]:
        text = "\n\n".join(line[0] for line in lines)
        if text:
            sections.append(text)
    part["text"] = "\n\n".join(sections)
    if "tokens" in part:
        from neo4j_agent_memory.model_calls import estimate_tokens

        part["tokens"] = estimate_tokens(part["text"])


def trace_fulltext_outputs(recording: str, expected: Any) -> Any:
    """The result differences the trace fulltext legs make, and no others."""
    if recording == "reasoning":
        for key in ("search", "similar"):
            for hit in expected[key]:
                if hit[0] == "trace":
                    hit[2] = sorted({*hit[2], "fulltext"})
        return expected
    if recording not in ("traces", "outcome_off", "outcome_v1"):
        return expected
    for key, part in expected.items():
        if isinstance(part, dict) and key != "no-embedder/u1":
            _translate_trace_part(recording, key, part)
    if recording != "traces":
        return expected

    for key, part in expected.items():
        if key == "no-embedder/u1" or "sections" not in part:
            continue
        changed = False
        for section in part["sections"]:
            if section[0] != "traces":
                continue
            if key.startswith("no-dedupe/") and key.endswith(("/u1", "/u1-c1")):
                section[1][:2] = reversed(section[1][:2])
                changed = True
            else:
                lines = [_replace_recorded_trace(line) if line[1] and line[1][0] == "fixed-0015" else line
                         for line in section[1]]
                changed = changed or lines != section[1]
                section[1] = lines
        if changed:
            _render_recorded_sections(part)

    # With no embedder only the fulltext leg runs. Its candidates are on/u1's less the vector-only
    # unrelated chore; pool-2/u1 holds the rendered unknown-outcome line that takes its place.
    base = expected["on/u1"]
    plain = expected["no-embedder/u1"]
    unknown = next(line for section in expected["pool-2/u1"]["sections"] if section[0] == "traces"
                   for line in section[1] if line[1][0] == "fixed-0001")
    trace_lines = [unknown if line[1][0] == "fixed-0040" else line
                   for section in base["sections"] if section[0] == "traces" for line in section[1]]
    plain["text"] = "\n\n".join([*(line[0] for line in trace_lines), plain["text"]])
    import copy

    plain["calls"] = copy.deepcopy([call for call in base["calls"]
                                    if call[1] not in (Q.MESSAGE_VECTOR_SEARCH_USER, Q.CONTEXT_TRACES_USER)])
    fulltext = _recorded_fulltext_ids("traces", "on/u1", next(call[2]["ids"] for call in plain["calls"]
                                                             if call[1] == Q.TRACES_STEPS))
    for call in plain["calls"]:
        if call[1] == Q.TRACES_STEPS:
            call[2]["ids"] = fulltext
    for leg in plain["legs"]:
        if leg[:2] == ["trace", "fulltext"]:
            leg[2:] = ["ran", len(fulltext), None]
    return expected
