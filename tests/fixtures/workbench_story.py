"""A reproducible returns desk. The definition contains no computed aggregates."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from neo4j_agent_memory import Memory, Scope, engine
from neo4j_agent_memory.write.graphrag_extract import schema_text
from write_fakes import ScriptedLLM, ent, learned, skill_, step_

NOW = datetime(2026, 7, 14, 18, tzinfo=UTC)
SUPPORT = "ag-support"
CATALOG = "ag-catalog"
CRITERIA = (
    "The refund or exchange amount is stated to the customer",
    "The return policy is cited whenever a request is refused or limited",
    "Only the customer's own orders are read or changed",
    "The customer is told what happens next and when",
)
TOOLS = ("lookup_customer", "get_order", "get_policies", "preview_refund", "issue_refund", "create_exchange",
         "create_return_label", "track_shipment")
CATALOG_TOOLS = ("search_catalog", "get_product", "check_stock")
MARKERS = (("skill_published", "Handle returns", 10), ("ontology_activated", "Orders", 6),
           ("skill_published", "Check eligibility", 4))
DRILLS = ("lookup_customer", "get_order", "track_shipment")
PRODUCTS = ("Kettle", "Shipping claim", "Returns policy", "Exchange", "Parcel", "Order 701", "Store credit")


@dataclass(frozen=True)
class Call:
    name: str
    status: str = "success"
    output: str = '{"ok": true}'
    duration: int = 125


@dataclass(frozen=True)
class ExampleRun:
    id: str
    days_ago: int
    kind: str
    steps: tuple[tuple[Call, ...], ...]
    success: bool | None
    judge: str | None
    score: float | None
    unmet: tuple[int, ...] = ()
    human: str | None = None
    tokens: tuple[int, ...] = (4,)
    agent: str = SUPPORT

    @property
    def start(self):
        return NOW - timedelta(days=self.days_ago, hours=1)


WORKED = ExampleRun("case-00", 2, "refund", (
    (Call("lookup_customer"),), (Call("get_order"),), (Call("get_policies"),),
    (Call("attach_evidence"), Call("preview_refund")), (Call("issue_refund"), Call("open_carrier_claim")),
), True, "success", .92, tokens=(9, 8, 4, 7, 5, 6, 4))
DIALOGUE = (
    ("user", "The kettle in order 701 arrived damaged.", None),
    ("assistant", "I found your account.", 1),
    ("user", "Can I return it?", None),
    ("assistant", "Your order is eligible under our returns policy.", 3),
    ("user", "Please issue the refund.", None),
    ("assistant", "I refunded $25 to your payment method. Allow three days.", 5),
    ("user", "Thanks.", None),
)


def _case(i):
    kind = ("return", "shipment", "exchange", "refund")[i % 4]
    outcome = True
    calls = (Call("lookup_customer"), Call("get_order"), Call("track_shipment"))
    if i in (7, 19):
        kind, outcome, calls = "warranty", False, (Call("get_policies", output='{"found": false}'),)
    elif i in (9, 13, 17, 21):
        outcome, calls = False, (Call("track_shipment", "timeout", "No response", 8000),)
    elif i in (11, 23):
        outcome, calls = False, (Call("issue_refund", output='{"error": "provider_unavailable"}'),)
    judged = i % 4 != 0
    value = ("success" if outcome else "partial" if i % 3 else "failure") if judged else None
    return ExampleRun(f"case-{i:02}", 13 - (i - 1) * 13 // 23, kind, tuple((call,) for call in calls),
                      outcome, value, (.88 if outcome else .35) if judged else None,
                      () if outcome else (2, 4), "failure" if i == 14 else None)


GENERATED = tuple(_case(i) for i in range(1, 25))
COMPLETED = (WORKED, *GENERATED)
OPEN = ExampleRun("open", 0, "return", (), None, None, None)
UNASSIGNED = tuple(ExampleRun(f"unassigned-{i}", 20 + i * 2, "legacy", (), bool(i % 2), None, None, agent="")
                   for i in range(4))
RUNS = (*COMPLETED, OPEN, *UNASSIGNED)

# Equal-length item codes with a shared first token. Their plain fuzzy ratios
# are the desired review similarities on either fulltext engine.
PAIRS = tuple(tuple(letter * (length - 1) + " " + suffix * (100 - length) for suffix in "xy")
              for length, letter in zip((88, 91, 83, 79, 42), "abcde", strict=True))
CODES = [name for pair in PAIRS for name in pair]
W = Scope.workspace()
A = Scope.agent(SUPPORT)


def _judge(prompt):
    case = next(r for r in COMPLETED if r.id in prompt)
    return json.dumps(dict(value=case.judge, score=case.score, rationale="Compared the receipt and reply.",
        criteria=[dict(index=i, met=i not in case.unmet, note="Checked.") for i in range(1, 5)]))


def _extract(prompt):
    return json.dumps(dict(entities=[ent(name, "location") for name in CODES if name in prompt], relations=[]))


async def _record(memory, run, number):
    s = Scope(f"cust-{number:02}", run.id, agent_id=run.agent or None)
    task = f"Check {run.kind} for {run.id}"
    await memory.runs.start(s, kind=run.kind, task=task, started_at=run.start)
    entities = []
    if run == WORKED:
        for product in PRODUCTS:
            entities.append((await memory.long_term.add_entity(s, product, "Product")).id)
    ids = {}
    if run.steps:
        tr = await memory.reasoning.start_trace(s, task, started_at=run.start)
        for i, group in enumerate(run.steps, 1):
            at = run.start + timedelta(seconds=i)
            step = await memory.reasoning.add_step(s, tr.id, action=group[0].name, created_at=at,
                                                   influenced=entities[i - 1:i] if i < 5 else entities[4:])
            ids[i] = step.id
            for call in group:
                output = json.loads(call.output) if call.output.startswith("{") else call.output
                await memory.reasoning.record_tool_call(s, step.id, call.name, {}, status=call.status, result=output,
                                                         duration_ms=call.duration, created_at=at)
    code = CODES[number - 1] if 1 <= number <= len(CODES) and run in GENERATED else ""
    dialogue = DIALOGUE if run == WORKED else (("user", f"{task} {code}", None),)
    await memory.short_term.add_messages(s, [
        dict(role=role, content=content, after_step_id=ids.get(after), token_count=tokens,
             created_at=run.start + timedelta(seconds=i))
        for i, ((role, content, after), tokens) in enumerate(zip(dialogue, run.tokens, strict=True))])
    if run.success is not None:
        end = run.start + timedelta(seconds=30)
        result = "Completed" if run.success else "Unable to complete"
        if run.steps:
            await memory.reasoning.complete_trace(s, tr.id, success=run.success, outcome=result, completed_at=end)
        if run.agent:
            await memory.agents.update(W, SUPPORT, judge_on_complete=bool(run.judge))
        await memory.runs.complete(s, success=run.success, outcome=result, completed_at=end)


async def seed(store, config):
    """Create the fixture through public calls and scripted write stages only."""
    now = NOW - timedelta(days=27)
    drill = ""
    llm = ScriptedLLM(by_format={
        "CriteriaJudgement": _judge, "Extracted": _extract,
        "Learned": lambda _: learned(skill_(drill, [step_(drill, [f"1.{DRILLS.index(drill) + 1}.1",
                                                                  f"2.{DRILLS.index(drill) + 1}.1"], drill)])),
    })
    cfg = config.with_values({"agents.enabled": True, "outcome.runs": True, "extract.enabled": True,
                              "resolve.enabled": True, "resolve.review": .4, "resolve.fuzzy_min": .4})
    m = Memory(store, config=cfg, clock=lambda: now, llm=llm)
    await m.setup()
    await m.agents.create(W, SUPPORT, name="Returns", expected_tools=TOOLS, criteria=CRITERIA[:3], judge_on_complete=True)
    await m.agents.create(W, CATALOG, name="Catalog", expected_tools=CATALOG_TOOLS)
    for i, case in enumerate(reversed(UNASSIGNED), 31):
        now = case.start
        await _record(m, case, i)
    now = NOW - timedelta(days=14)
    await m.agents.update(W, SUPPORT, criteria=CRITERIA)
    for number, case in enumerate(GENERATED, 1):
        now = case.start
        await _record(m, case, number)
        if number == 2:
            now += timedelta(minutes=2)
            for drill in DRILLS:
                job = await m.skills.distill(A, conversation_ids=["case-01", "case-02"])
                report = await engine.run_stage(m, "skills", A, [job.id])
                assert not report.failed, report
    now = NOW
    await _record(m, WORKED, 0)
    await m.flush()
    for case in COMPLETED:
        if case.human:
            await m.verdicts.record(W, conversation_id=case.id, value=case.human, by="reviewer")
    for item in await m.review.pending(W):
        if item.similarity == .42:
            await m.review.decide(W, item.id, "reject", by="reviewer")
    for kind, label, ago in MARKERS:
        await m.runs.add_marker(W, kind, label, NOW - timedelta(days=ago), agent_id=SUPPORT)
    for name, members in (("before", [r for r in COMPLETED if r.days_ago > 4]),
                          ("after", [r for r in COMPLETED if r.days_ago <= 4]),
                          ("held out", COMPLETED[4::5])):
        await m.run_sets.create(A, name=name, conversation_ids=[r.id for r in members], held_out=name == "held out")
    ontology = await m.ontologies.create(W, "orders", name="Orders", schema=schema_text("general"), source="template")
    await m.ontologies.assign(W, SUPPORT, ontology.latest_revision.id)
    await _record(m, OPEN, 30)
    return m
