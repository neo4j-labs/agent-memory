"""Convert the support-desk trajectories (conversation JSON) to OTLP/JSON for agentest.

Each trajectory becomes one trace: an invoke_agent span with the first user
message and the last assistant reply, plus one execute_tool span per tool call.
Standard library only.

Usage: python convert_trajectories.py <trajectories dir> <output dir>
"""

import glob
import json
import os
import sys


def attr(key, value):
    return {"key": key, "value": {"stringValue": value}}


def msg(role, text):
    return {"role": role, "parts": [{"type": "text", "content": text or ""}]}


def convert(src, dst, index):
    with open(src, encoding="utf-8") as fh:
        conv = json.load(fh)["conversation"]
    tid = format(index, "032x")
    root = format(index, "016x")
    user = next((m.get("content") for m in conv if m.get("role") == "user"), "")
    final = ""
    for m in conv:
        if m.get("role") == "assistant" and m.get("content") and not m.get("tool_calls"):
            final = m["content"]
    if not final:
        for m in reversed(conv):
            if m.get("role") == "assistant" and m.get("content"):
                final = m["content"]
                break
    spans = [
        {
            "traceId": tid,
            "spanId": root,
            "name": "invoke_agent support_desk",
            "startTimeUnixNano": "1700000000000000000",
            "endTimeUnixNano": "1700000000100000000",
            "attributes": [
                attr("gen_ai.operation.name", "invoke_agent"),
                attr("gen_ai.agent.name", "support_desk"),
                attr("gen_ai.input.messages", json.dumps([msg("user", user)])),
                attr("gen_ai.output.messages", json.dumps([msg("assistant", final)])),
            ],
        }
    ]
    n = 0
    for m in conv:
        for tc in m.get("tool_calls") or []:
            n += 1
            res = tc.get("result")
            spans.append(
                {
                    "traceId": tid,
                    "spanId": format(index * 1000 + n, "016x"),
                    "parentSpanId": root,
                    "name": "execute_tool " + str(tc.get("name")),
                    "startTimeUnixNano": str(1700000000000000000 + n * 1000000),
                    "endTimeUnixNano": str(1700000000000000000 + n * 1000000 + 1),
                    "attributes": [
                        attr("gen_ai.operation.name", "execute_tool"),
                        attr("gen_ai.tool.name", str(tc.get("name"))),
                        attr("gen_ai.tool.call.arguments", json.dumps(tc.get("arguments") or {})),
                        attr(
                            "gen_ai.tool.call.result",
                            res if isinstance(res, str) else json.dumps(res),
                        ),
                    ],
                }
            )
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}) + "\n")


def main():
    src_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, "*.json")))
    for i, src in enumerate(files, start=1):
        name = os.path.basename(src)[: -len(".json")] + ".otlp.json"
        convert(src, os.path.join(out_dir, name), i)
    sys.stdout.write(f"converted {len(files)} trajectories to {out_dir}" + "\n")


if __name__ == "__main__":
    main()
