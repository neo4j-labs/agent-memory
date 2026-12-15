"""Apply trace search and rendering changes to the historical recordings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neo4j_agent_memory import queries as Q


_EXPECTED = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "trace_fulltext_expected.json").read_text()
)


def trace_fulltext_outputs(recording: str, expected: Any) -> Any:
    for key, change in _EXPECTED.get(recording, {}).items():
        if "value" in change:
            expected[key] = change["value"]
            continue
        part = expected[key]
        part.update({name: value for name, value in change["fields"].items() if name != "trace_step_ids"})
        if "calls" in change["fields"]:
            old = "MATCH (j:PipelineMeta {id: $jobId, workspaceId: ''}) RETURN j.nextStatement AS nextStatement"
            part["calls"] = [["read", Q.FORGET_JOB, params] if query == old else [tag, query, params]
                             for tag, query, params in change["fields"]["calls"]]
        if "trace_step_ids" in change["fields"]:
            read = next(call for call in part["calls"] if call[:2] == ["read", Q.TRACES_STEPS])
            read[2]["ids"] = change["fields"]["trace_step_ids"]
    if recording == "traces":
        # #502: these two traces-on cases used to skip a second success too
        # long for the 150-token share and include the shorter warning.
        for scope in ("u1", "u1-c1"):
            key = f"budget/{scope}"
            case = expected[key]
            (_, runs), excerpts = expected[f"on/{scope}"]["sections"]
            first, cut, _, warning = runs
            assert len(cut[0]) > 150 * 4 and warning[1] == ["fixed-0009"]
            assert case["sections"] == [["traces", [first, warning]], excerpts]
            messages = [line[0] for line in excerpts[1]]
            assert case["text"] == "\n\n".join((first[0], warning[0], *messages)) and case["tokens"] == 167
            expected[key] = {**case, "sections": [["traces", [first]], excerpts],
                             "text": "\n\n".join((first[0], *messages)), "tokens": 98}
        for case in expected.values():
            mark_trace_cuts(case)
    return expected


def mark_trace_cuts(case: dict) -> None:
    """#557 changes four distinct lines in the traces and outcome-off recordings.
    Translate only their numbering and the endings shortened by the new heading."""
    def mark(line: str) -> str:
        if "Steps: 1. Called e for step 5 " in line:
            return (line.replace("Steps: 1.", "Steps (3 of 8 shown): 6.")
                    .replace("; 2. Called b", "; 7. Called b").replace("; 3. Called f", "; 8. Called f"))
        if "Steps: 1. Called move_booking for step 1 " in line:
            return line.replace("Steps: 1.", "Steps (1 of 2 shown): 2.").replace(" Outcome: Moved.", "…")
        if "Steps: 1. Called f for step 7 " in line:
            return line.replace("Steps: 1.", "Steps (1 of 8 shown): 8.").replace(" success:…", "…")
        if "Steps: 1. Called renew_permit (1) " in line:
            return line.replace("Steps: 1.", "Steps (1 of 2 shown): 2.").replace(" Tools used:…", " Tools…")
        return line

    before = case["text"]
    case["text"] = "\n\n".join(mark(line) for line in before.split("\n\n"))
    if "sections" in case and case["text"] != before:
        assert case["tokens"] == (len(before) + 3) // 4
        case["tokens"] = (len(case["text"]) + 3) // 4
        case["sections"] = [[name, [[mark(text), *fields] for text, *fields in lines]]
                            for name, lines in case["sections"]]
