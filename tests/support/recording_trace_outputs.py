"""Apply the reviewed trace-fulltext results to the historical recordings."""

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
    return expected
