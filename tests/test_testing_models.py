"""The stand-in models shipped in `neo4j_agent_memory.testing`: deterministic, every default reply
valid for the output model a stage asks for, and a flush with every model-backed stage on that
runs on them alone, on both engines."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding
from neo4j_agent_memory.write import criteria
from neo4j_agent_memory.write.communities import CommunitySummary, CommunitySummaryV1
from neo4j_agent_memory.write.distill import Distilled, DistilledV3
from neo4j_agent_memory.write.extract import Extracted
from neo4j_agent_memory.write.learn import Learned
from neo4j_agent_memory.write.outcome import Judged
from neo4j_agent_memory.write.reconcile import Reconciled
from neo4j_agent_memory.write.resolve import Judgement
from neo4j_agent_memory.write.summarize import Summary

T0 = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
SLOT = (r"(?:on|to) the (\w+) plan", "Northwind Labs", "database plan")


def teacher(**replies) -> ScriptedLLM:
    return ScriptedLLM(
        replies or None,
        entities={"Dana": ("person", "The user's manager"), "Northwind Labs": ("organization", None),
                  "Northwind Labs Berlin": ("organization", "Northwind's Berlin office"),
                  "Acme Postgres": ("object", "A managed database")},
        relations=[("Dana", r"\bworks?\b", "Northwind Labs", "WORKS_AT"),
                   ("Northwind Labs", r"\bruns?\b|\buses?\b", "Acme Postgres", "USES")],
        slots=[SLOT],
    )


def ask(llm: ScriptedLLM, output: type, prompt: str, system: str = "You read records.") -> str:
    return llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                      response_format=output).content


# Each prompt in the shape the stage renders it (write/windows.py, write/resolve.py, write/reconcile.py,
# write/summarize.py, write/outcome.py, write/criteria.py, write/learn.py, write/communities.py).
WINDOW = """Messages:

[1] TARGET 2026-03-02 (Monday) user: Dana works at Northwind Labs. We are on the Standard plan.

[2] CONTEXT 2026-03-02 (Monday) assistant: Noted.

[3] TARGET 2026-03-02 (Monday) user: Northwind Labs runs Acme Postgres. Northwind Labs upgraded from the Standard
    plan to the Premium plan.

[4] TARGET undated user: From now on, please always answer in French.

[5] TARGET 2026-03-03 (Tuesday) user: I prefer short answers.

[6] TARGET 2026-03-03 (Tuesday) user: We decided to stay in eu-central.

[7] TARGET 2026-03-03 (Tuesday) user: The weather is fine."""

JUDGE = """Entry A
Name: Northwind Labs
Other names: none
Description: none
Mentioned in:
- [2026-03-02] user: Dana works at Northwind Labs.

Entry B
Name: Northwind Labs Berlin
Other names: none
Description: none
Mentioned in:
- [2026-03-02] user: Northwind Labs Berlin upgraded."""

PAIRS = """Pairs:

[1] EARLIER 2026-03-02 fact: Northwind Labs: database plan is Standard.
    LATER 2026-03-03 fact: Northwind Labs: database plan is Premium. (about 2026-03)

[2] EARLIER 2026-03-02 fact: Northwind Labs: database plan is Premium.
    LATER 2026-03-03 fact: We are on the premium plan.

[3] EARLIER 2026-03-02 preference (general): The user prefers: short answers.
    LATER 2026-03-03 fact: The user said: The weather is fine."""

REFLECT = """OBSERVATIONS:

[1] 2026-03-02
    The user discussed: Dana works at Northwind Labs.

[2] 2026-03-03
    The user discussed: the Premium plan."""

RECORD = """[TASK]
    Fix the connection errors
[CRITERIA]
{criteria}
[MESSAGE]
    user: The connection errors stopped after the pooler restart.
[OUTCOME]
    Restarted the pooler."""

RUNS = """Runs:

Run 1 (succeeded)
Task: Fix connection errors for Northwind Labs
Step 1.1: Called check_pool
Call 1.1.1: check_pool status success
  input: {"db": "main"}
  result: saturated
Step 1.2: Called restart_pool
Call 1.2.1: restart_pool status success
Outcome: Done.

Run 2 (failed)
Task: Fix connection errors on Acme Postgres
Step 2.1: Called drop_table
Call 2.1.1: drop_table status success

Run 3 (succeeded)
Task: Fix connection errors in eu-central
Step 3.1: Called check_pool
Call 3.1.1: check_pool status success"""

COMMUNITY = """ENTITIES (3 in this group; the 3 most mentioned are listed)
- Dana (person): The user's manager
- Northwind Labs (organization, also called Northwind)
- Acme Postgres (object): A managed
    database
RELATIONS
- Dana WORKS_AT Northwind Labs
FACTS
- Northwind Labs: database plan is Premium. (fact)"""


def test_importing_the_package_does_not_load_the_stand_ins():
    script = "import sys, neo4j_agent_memory; print('neo4j_agent_memory.testing' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_embedder_keeps_the_documentation_vectors():
    """The vectors of the documentation's stand-in (tests/docs_models), recorded from it."""
    embedder = ScriptedEmbedder()
    nonzero = lambda vector: [(i, round(v, 12)) for i, v in enumerate(vector) if v]  # noqa: E731
    assert nonzero(embedder.embed_query("Dana prefers aisle seats")) == [(15, 0.5), (124, 0.5), (228, 0.5), (240, -0.5)]
    assert nonzero(embedder.embed_query("")) == [(0, 1.0)]
    assert embedder.calls == 2 and len(embedder.embed_query("x")) == 256 and embedder.calls == 3
    small = ScriptedEmbedder(64)
    assert nonzero(small.embed_query("Dana prefers aisle seats")) == [(15, 0.5), (36, 0.5), (48, -0.5), (60, 0.5)]
    assert (scripted_embedding().model, scripted_embedding().dimensions) == ("scripted-embedder", 256)
    assert scripted_embedding(64).dimensions == 64
    with pytest.raises(ValueError):
        ScriptedEmbedder(0)


def test_every_default_reply_validates():
    llm = teacher()
    distilled = Distilled.model_validate_json(ask(llm, Distilled, WINDOW)).items
    kinds = [(item.message, item.kind) for item in distilled]
    assert kinds == [(1, "fact"), (3, "fact"), (4, "instruction"), (5, "preference"), (6, "decision"), (7, "fact")]
    # A slot fact takes the value of the slot's last match in the message, continuation lines included.
    assert [(i.subject, i.predicate, i.object) for i in distilled[:2]] == [
        ("Northwind Labs", "database plan", "Standard"), ("Northwind Labs", "database plan", "Premium")]
    assert distilled[1].text == "Northwind Labs: database plan is Premium."
    assert distilled[5].text == "The user said: The weather is fine." and distilled[4].chosen
    v3 = DistilledV3.model_validate_json(ask(llm, DistilledV3, WINDOW)).items
    assert [i.about_speaker for i in v3] == [False, False, True, True, True, True]

    extracted = Extracted.model_validate_json(ask(llm, Extracted, WINDOW))
    assert [(e.name, e.type) for e in extracted.entities] == [
        ("Dana", "person"), ("Northwind Labs", "organization"), ("Acme Postgres", "object")]
    assert [(r.source, r.type, r.target) for r in extracted.relations] == [
        ("Dana", "WORKS_AT", "Northwind Labs"), ("Northwind Labs", "USES", "Acme Postgres")]

    assert Judgement.model_validate_json(ask(llm, Judgement, JUDGE)).same == "yes"
    assert Judgement.model_validate_json(ask(llm, Judgement, JUDGE.replace("Northwind Labs Berlin", "Dana"))).same == "no"
    assert Judgement.model_validate_json(ask(llm, Judgement, "nothing to read")).confidence == 0.5

    decisions = Reconciled.model_validate_json(ask(llm, Reconciled, PAIRS)).decisions
    assert [(d.pair, d.relation) for d in decisions] == [(1, "supersedes"), (2, "compatible"), (3, "compatible")]
    assert decisions[0].reason == "The database plan changed from Standard to Premium."

    summary = Summary.model_validate_json(ask(llm, Summary, WINDOW)).summary
    assert summary.startswith("The user discussed: Dana works at Northwind Labs; ") and summary.endswith(".")
    assert Summary.model_validate_json(ask(llm, Summary, REFLECT)).summary.strip()

    assert Judged.model_validate_json(ask(llm, Judged, RECORD.format(criteria="No criteria."))).verdict == "cannot_tell"
    assert Judged.model_validate_json(ask(llm, Judged, "[MESSAGE]\n    user: thanks, it works")).verdict == "succeeded"

    for count, lines, value in [(0, "No criteria. Use the recorded outcome.", "cannot_tell"),
                                (1, "1. The connection errors stopped", "success"),
                                (5, "1. The errors stopped\n2. The pooler restarted\n3. A ticket was filed\n"
                                    "4. Connection errors gone\n5. Nothing", "partial")]:
        output = criteria.response(count)
        judged = output.model_validate_json(ask(llm, output, RECORD.format(criteria=lines)))
        assert [c.index for c in judged.criteria] == list(range(1, count + 1)) and judged.value == value
    # A criterion's words of four letters or more are looked for in the record outside the criteria block.
    judged = criteria.response(5).model_validate_json(ask(llm, criteria.response(5), RECORD.format(
        criteria="1. The errors stopped\n2. The pooler restarted\n3. A ticket was filed\n4. Connection errors gone\n5. Nothing")))
    assert [c.met for c in judged.criteria] == [True, True, False, False, False] and judged.score == 0.4
    assert judged.criteria[2].note == "missing: ticket"

    learned = Learned.model_validate_json(ask(llm, Learned, RUNS))
    assert [(s.name, s.sources) for s in learned.skill.steps] == [
        ("call check_pool", ["1.1.1", "3.1.1"]), ("call restart_pool", ["1.2.1"])]
    assert (learned.skill.name, learned.skill.intent) == ("fix-connection-errors", "fix connection errors")
    assert learned.skill.components[0].sources == ["1.1.1"] and learned.rules == [] and learned.decisions == []
    fallback = Learned.model_validate_json(ask(llm, Learned, "Runs:\n\nRun 1 (succeeded)\nTask: Answer\nStep 1.1: Said hello"))
    assert fallback.skill.steps[0].sources == ["1.1"]

    for output in (CommunitySummary, CommunitySummaryV1):
        community = output.model_validate_json(ask(llm, output, COMMUNITY))
        assert community.title == "Northwind Labs and related work"
        assert community.summary == "This group connects Dana, Northwind Labs, Acme Postgres. It is a stand-in summary."


def test_an_output_with_no_reply_raises_lookup_error_naming_it():
    class ProbeOutput:
        pass

    llm = ScriptedLLM()
    with pytest.raises(LookupError, match="'ProbeOutput'"):
        llm.invoke("a prompt", response_format=ProbeOutput)
    with pytest.raises(LookupError, match="'text'"):
        llm.invoke("a prompt")
    assert llm.calls == {"ProbeOutput": 1, "text": 1}


def test_replies_add_or_replace_a_default():
    llm = ScriptedLLM({"Summary": lambda input: '{"summary": "Replaced."}', "text": lambda input: "plain"})
    assert llm.invoke(WINDOW, response_format=Summary).content == '{"summary": "Replaced."}'
    assert llm.invoke("anything").content == "plain"
    assert Judged.model_validate_json(llm.invoke("thanks", response_format=Judged).content).verdict == "succeeded"
    with pytest.raises(TypeError, match="replies"):
        ScriptedLLM({"Summary": "not a function"})
    with pytest.raises(TypeError, match="entities"):
        ScriptedLLM(entities={"Dana": ("person",)})
    with pytest.raises(TypeError, match="relations"):
        ScriptedLLM(relations=[("Dana", "works", "Northwind")])
    with pytest.raises(TypeError, match="slots"):
        ScriptedLLM(slots=[("(x)", "the user", 3)])


def test_a_pattern_that_cannot_teach_raises_value_error_naming_the_argument():
    with pytest.raises(ValueError, match="slots: the pattern 'budget is now' has no group"):
        ScriptedLLM(slots=[("budget is now", "the user", "budget")])
    with pytest.raises(ValueError, match=r"slots: bad pattern '\(unclosed'"):
        ScriptedLLM(slots=[("(unclosed", "the user", "budget")])
    with pytest.raises(ValueError, match=r"relations: bad verb pattern 'works\['"):
        ScriptedLLM(relations=[("Dana", "works[", "Northwind", "WORKS_AT")])


async def test_calls_and_last_prompt_record_each_call():
    llm = teacher()
    assert llm.last_prompt("Summary") is None and llm.calls["Summary"] == 0
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": WINDOW}]
    response = await llm.ainvoke(messages, response_format=Summary)
    assert response.usage.request_tokens == 100 and response.usage.response_tokens == 20
    shown = llm.last_prompt("Summary")
    assert shown == messages and shown is not messages
    shown[0]["content"] = "changed"
    assert llm.last_prompt("Summary") == messages
    await llm.ainvoke("one prompt", response_format=Summary)
    assert llm.last_prompt("Summary") == "one prompt" and llm.calls["Summary"] == 2
    assert llm.model_name == "scripted-llm" and llm.supports_structured_output is True


SEEDED = f"""
import json, sys
sys.path.insert(0, {os.path.dirname(__file__)!r})
from test_testing_models import (COMMUNITY, JUDGE, PAIRS, RECORD, REFLECT, RUNS, WINDOW, ask, teacher)
from neo4j_agent_memory.testing import ScriptedEmbedder
from neo4j_agent_memory.write import criteria
from neo4j_agent_memory.write.communities import CommunitySummary
from neo4j_agent_memory.write.distill import Distilled, DistilledV3
from neo4j_agent_memory.write.extract import Extracted
from neo4j_agent_memory.write.learn import Learned
from neo4j_agent_memory.write.outcome import Judged
from neo4j_agent_memory.write.reconcile import Reconciled
from neo4j_agent_memory.write.resolve import Judgement
from neo4j_agent_memory.write.summarize import Summary
llm, embedder = teacher(), ScriptedEmbedder()
out = [embedder.embed_query(text) for text in (WINDOW, PAIRS, "Dana", "")]
for output, prompt in [(Distilled, WINDOW), (DistilledV3, WINDOW), (Extracted, WINDOW), (Judgement, JUDGE),
                       (Reconciled, PAIRS), (Summary, WINDOW), (Summary, REFLECT), (Judged, RECORD),
                       (criteria.response(1), RECORD.format(criteria="1. errors stopped")), (Learned, RUNS),
                       (CommunitySummary, COMMUNITY)]:
    out.append(ask(llm, output, prompt))
print(json.dumps(out))
"""


def test_replies_and_vectors_are_the_same_under_any_hash_seed():
    outputs = [subprocess.run([sys.executable, "-c", SEEDED], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")]
    assert outputs[0] == outputs[1] and len(json.loads(outputs[0])) == 15


# --- Every model-backed stage on the stand-ins, on both engines --------------------------------


def ticking():
    ticks = iter(range(100000))
    return lambda: T0 + timedelta(minutes=next(ticks))


ALL_STAGES = {"distill.enabled": True, "extract.enabled": True, "resolve.enabled": True, "resolve.judge": True,
              "reconcile.enabled": True, "summarize.enabled": True, "outcome.enabled": True,
              "outcome.conversations": True}


async def test_a_flush_with_every_stage_on_runs_on_the_stand_ins(store):
    llm, embedder = teacher(), ScriptedEmbedder()
    config = MemoryConfig(embedding=scripted_embedding()).with_values(ALL_STAGES)
    memory = Memory(store, embedder=embedder, config=config, llm=llm, clock=ticking())
    await memory.setup()
    await memory.remember(Scope("u1", conversation_id="c1"), [
        {"role": "user", "content": "Dana works at Northwind Labs. We are on the Standard plan."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "I prefer short answers."}])
    await memory.remember(Scope("u1", conversation_id="c2"), [
        {"role": "user", "content": "Northwind Labs Berlin upgraded from the Standard plan to the Premium plan."},
        {"role": "assistant", "content": "Done: you are on the Premium plan now."},
        {"role": "user", "content": "Thanks, that works."}])
    result = await memory.flush()
    assert not result.failed, [r.failed for r in result.stages]
    for stage in ("distill", "extract", "reconcile", "summarize", "outcome"):
        report = result.stage(stage)
        assert report is not None and sum(report.written.values()) >= 1, (stage, report)
    assert result.stage("reconcile").written.get("superseded_by") == 1
    # "Northwind Labs" and "Northwind Labs Berlin" score in the judge's band: the judge is asked once.
    assert result.stage("resolve") is not None and llm.calls["Judgement"] >= 1
    assert embedder.calls >= 1

    learner = Memory(store, embedder=embedder, config=MemoryConfig(embedding=scripted_embedding()).with_values(
        {"learn.enabled": True}), llm=llm, clock=ticking())
    for i, task in enumerate(("Fix connection errors for Northwind Labs", "Fix connection errors on Acme Postgres")):
        scope = Scope("u1", conversation_id=f"run{i}")
        trace = await learner.reasoning.start_trace(scope, task)
        for tool in ("check_pool", "restart_pool"):
            step = await learner.reasoning.add_step(scope, trace.id, action=f"Called {tool}", observation="ok")
            await learner.reasoning.record_tool_call(scope, step.id, tool, {"db": "main"}, result="ok", status="success")
        await learner.reasoning.complete_trace(scope, trace.id, outcome="The errors stopped.", success=True)
    learned = await learner.learn(Scope("u1"))
    report = learned.stage("learn")
    assert report is not None and not report.failed and report.written.get("skills", 0) >= 1, report
    assert llm.calls["Learned"] >= 1
