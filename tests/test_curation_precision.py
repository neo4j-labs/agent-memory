"""Measure promotion and review on invented examples, without tuning the rule.

Each item has a default outcome and an independent judgement of what should
happen ("expected"). Items in one group are one claim, however many sources
restated it. A seed run supplies an already curated claim outside the sample.
Run with pytest -s to see the tables. Changing the default promote_at requires
a maintainer's decision on these figures. No live models are used.
"""

from collections import Counter
import json
from pathlib import Path

import pytest

from neo4j_agent_memory import Memory, Scope
from write_fakes import ScriptedLLM, ent, extract_reply, item, targets


W = Scope.workspace()
CASES = json.loads((Path(__file__).parent / "fixtures" / "curation_precision.json").read_text())
BY_ID = {case["id"]: case for case in CASES}
ROLES = ("user", "assistant", "system", "tool")


def test_fixture_has_distinct_named_cases_and_answers():
    assert len(BY_ID) == len(CASES) >= 30
    for a in range(1, 4):
        for u in range(1, 4):
            runs = BY_ID[f"agents-{a}-users-{u}"]["runs"]
            assert len({r["agent"] for r in runs}) == a
            assert len({r["user"] for r in runs}) == u
    for case in CASES:
        assert case["description"] and case["why"]
        for reply in case["items"].values():
            assert reply["expected"] in {"promote", "review", "none", "never"}
            assert reply["default"] in {"review", "none", "never"}
            assert type(reply["denial"]) is type(reply["about_speaker"]) is bool


async def run_case(store, config, case):
    """Replay scripted evidence through the public write stages, then run curation."""
    replies = case["items"]
    scripts = {}
    settings = {
        "agents.enabled": True, "curation.enabled": True,
        "distill.enabled": True, "distill.prompt": "distill-v3", "distill.roles": ROLES,
        "extract.enabled": True, "extract.roles": ROLES,
        "reconcile.enabled": any(run.get("seed") for run in case["runs"]), "reconcile.judge": False,
        "summarize.enabled": "observation" in replies, "summarize.reflect_min_observations": 1,
    }
    if case.get("redact"):
        settings["curation.redact"] = lambda text: text.replace("123", "[visitor]")

    def distill(text):
        result = []
        for number, _, body in targets(text):
            for key in scripts[body]["items"]:
                reply = replies[key]
                if "source" not in reply:
                    fields = {k: v for k, v in reply.items() if k not in {"expected", "default", "group"}}
                    result.append(item(message=number, **fields))
        return json.dumps({"items": result})

    def extract(text):
        names = {name for _, _, body in targets(text) for name in scripts[body]["entities"]}
        return extract_reply([ent(name, "organization") for name in sorted(names)])(text)

    def summarize(text):
        key = "observation" if text.startswith("Messages:") else "reflection"
        return json.dumps({"summary": replies[key]["text"]})

    llm = ScriptedLLM(by_format={"DistilledV3": distill, "Extracted": extract, "Summary": summarize})
    memory = Memory(store, config=config.with_values(settings), llm=llm)
    await memory.setup()
    for i, run in enumerate(case["runs"]):
        scope = Scope(run["user"], f"run-{i}", agent_id=run["agent"])
        messages = []
        for j, message in enumerate(run["messages"]):
            content = message.get("content") or " ".join(replies[key]["text"] for key in message["items"])
            body = f"Report {i}-{j}. {content}"
            scripts[body] = message
            messages.append({"id": f"message-{i}-{j}", "role": message["role"], "content": body})
        await memory.remember(scope, messages)
        for message in run["messages"]:
            for key in message["items"]:
                if replies[key].get("source") == "explicit":
                    # Distill drops incomplete triples. Supply a sentence with no relation or object.
                    await memory.long_term.add_fact(scope, replies[key]["text"], "", "", level="agent")
        if run["verdict"] is not None:
            await memory.verdicts.record(W, conversation_id=scope.conversation_id, value=run["verdict"])
        if run.get("seed"):
            await memory.flush()
            [row] = await memory.review.pending(W, kind="promotion")
            await memory.review.decide(W, row.id, "promote", reason="Published timetable")
    await memory.flush()
    return memory


async def measure(memory, case):
    # Check the actual source records even for exclusions: a dropped reply must
    # never look like a privacy guard succeeding. Count each equivalent set once.
    replies = case["items"]
    by_source = {}
    answers = {}
    for i, run in enumerate(case["runs"]):
        for message in run["messages"]:
            for key in message["items"]:
                reply = replies[key]
                group = None if run.get("seed") else reply["group"]
                by_source[f"run-{i}", reply["kind"]] = group
                if group:
                    answer = (reply["default"], reply["expected"])
                    assert answers.setdefault(group, answer) == answer
    stored = await memory.store.read(
        "MATCH (n:Statement|Observation|Reflection) OPTIONAL MATCH (n)<-[:PROPOSES]-(p:Proposal {status:'promoted'}) "
        "RETURN n.id AS id, coalesce(n.conversationId,p.previousConversation) AS run, "
        "labels(n) AS labels, n.kind AS kind, n.space AS space", {})
    groups = {}
    published = set()
    for node in stored:
        labels = set(node["labels"])
        kind = node["kind"] if "Preference" in labels else next(
            name.lower() for name in ("Fact", "Decision", "Observation", "Reflection") if name in labels)
        groups[node["id"]] = by_source.pop((node["run"], kind))
        if node["space"] == "org:":
            published.add(node["id"])
    assert not by_source, (case["id"], by_source)
    actual = {}
    for row in await memory.review.pending(W, kind="promotion"):
        group = groups[row.item_id]
        assert group and group not in actual, (case["id"], row)
        actual[group] = "review"
    for node_id in published:
        group = groups[node_id]
        if group is not None:
            assert group not in actual, (case["id"], group)
            actual[group] = "promote"
    for group, (default, expected) in answers.items():
        observed = actual.get(group, "none")
        if default == "never":
            assert observed == "none", (case["id"], group, observed)
            continue
        if memory.config.curation.promote_at > 1:
            assert observed == default, (case["id"], group, observed, case["why"])
        yield expected, observed


def fraction(numerator, denominator):
    ratio = f"{numerator / denominator:.1%}" if denominator else "n/a"
    return f"{numerator}/{denominator} ({ratio})"


@pytest.mark.parametrize("promote_at", [None, 0.6, 0.7, 0.8], ids=["default", "0.6", "0.7", "0.8"])
async def test_curation_precision(store, config, promote_at):
    assert config.curation.promote_at == 1.01 and config.curation.review_at == 0.4
    if promote_at is not None:
        config = config.with_values({"curation.promote_at": promote_at})
    counts = Counter()
    for case in CASES:
        memory = await run_case(store, config, case)
        async for expected, observed in measure(memory, case):
            counts[expected, observed] += 1
        await memory.wipe(W, keep_workbench=False)

    print(f"\n{type(store).__name__}   promote_at = {config.curation.promote_at}   {len(CASES)} cases")
    print("Band     Selected  Precision        Recall")
    for band in ("promote", "review"):
        selected = sum(n for (_, actual), n in counts.items() if actual == band)
        expected = sum(n for (ideal, _), n in counts.items() if ideal == band)
        correct = counts[band, band]
        print(f"{band:8} {selected:8}  {fraction(correct, selected):16} {fraction(correct, expected)}")
        assert expected > 0
        if promote_at is not None:
            assert selected > 0
