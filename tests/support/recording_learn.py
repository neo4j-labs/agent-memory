"""Account for #501's success requirement in the original judged-outcome recording.

Keep the input, IDs, clock and recording intact. The stale, unjudged fare and lone
refund families now fail eligibility. Only their requests, dependent operations
and counts disappear. Each skipped family write also saves one clock tick.
"""

import json
from datetime import datetime, timedelta


def require_success(expected: dict) -> dict:
    ids = expected["ids"]
    skipped = {ids["stale"]: 1, ids["gaveup"]: 2, ids["lone"]: 1}
    notes = [f"family of trace {tid}: {n} trace(s), no success or fewer than learn.min_traces; not distilled"
             for tid, n in skipped.items()]
    skills, decisions, ticks = set(), set(), set()
    for key, data in expected.items():
        if not key.endswith("/u1"):
            continue
        for kind, batch, *_ in data["calls"]:
            if kind != "write_batch":
                continue
            props = batch[0][1]
            for skill in props.get("skills", []):
                if skill.get("leaderTraceId") in skipped:
                    skills.add(skill["id"])
                    ticks.add(props["now"]["$datetime"])
                    decisions.update(d["id"] for _, p in batch for d in p.get("statements", []))
    assert (len(skills), len(decisions), len(ticks)) == (3, 4, 15)
    versions = {d["version"] for d in expected["skip/u1"]["digests"] if d["skill"] in skills}

    for key, data in expected.items():
        if key == "ids":
            continue
        data["digests"] = [d for d in data["digests"] if d["skill"] not in skills]
        report, = data["report"]
        if not key.endswith("/shared"):
            report[7][:0] = notes
            counts = report[3]
            if key.endswith("/u1-again"):
                counts["unchanged"] -= 3
                if "checked" in counts:
                    counts["checked"] -= 3
            else:
                report[1] -= 3
                report[2] -= 3
                for name, n in dict(families=3, skills=3, versions=3, components=3, steps=4,
                                    decisions=4, precedents=2, grounding_links=7).items():
                    if name in counts:
                        counts[name] -= n
                eligible = [r for r in data["requests"] if "(succeeded)" in r["messages"][-1]["content"]]
                assert len(data["requests"]) - len(eligible) == 3
                data["requests"] = eligible

        kept = []
        for call in data["calls"]:
            if call[0] == "write_batch":
                params = call[1][0][1]
                if params["now"]["$datetime"] in ticks:
                    # One family's version check, decision searches and write barrier.
                    while kept[-1][0] == "read":
                        read = kept.pop()
                        if read[2].get("skillIds") or key == "learn/u1":
                            break
                    continue
                if key == "decisions/u1" and "rows" in params:
                    params["rows"] = [r for r in params["rows"] if r["id"] not in decisions]
                when = params["now"]["$datetime"]
                shifted = datetime.fromisoformat(when) - timedelta(seconds=sum(t < when for t in ticks))
                call = json.loads(json.dumps(call).replace(when, shifted.isoformat()))
            elif call[2].get("id") in decisions:
                continue
            elif key == "grounding/u1-again":
                params = call[2]
                if "versionIds" in params:
                    params["versionIds"] = [v for v in params["versionIds"] if v not in versions]
                if "tools" in params:
                    params["tools"] = [t for t in params["tools"] if t not in {"lookup_fare", "refund_ticket", "xcancel"}]
            kept.append(call)
        data["calls"] = kept
    return expected
