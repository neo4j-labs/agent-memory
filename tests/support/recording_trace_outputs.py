"""Apply the trace fulltext and first-cut changes to the historical recordings."""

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
    return expected
