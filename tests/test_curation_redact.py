"""Redaction runs on human-readable fields without changing graph identities."""

import pytest

from neo4j_agent_memory import ConfigError
from support.skill_scenarios import A, W, finish, run, setup


def test_invalid_hook_and_identity(config):
    class Hook:
        def __deepcopy__(self, memo):
            raise AssertionError("hook must not be copied")

        def __call__(self, text):
            return text

    fn = Hook()
    assert config.with_values({"curation.redact": fn}).to_dict()["curation.redact"] is fn
    with pytest.raises(ConfigError):
        config.with_values({"curation.redact": "replace"})


@pytest.mark.parametrize("redact", [False, True])
async def test_skill_hook_covers_draft_steps_and_markdown(store, config, redact):
    hook = (lambda text: text.replace("book", "reserve")) if redact else None
    memory = await setup(store, config.with_values({"curation.redact": hook}))
    traces = [await run(memory, cid) for cid in ("first", "second")]
    job = await memory.skills.distill(A, conversation_ids=["first", "second"])
    sid = await finish(memory, A, job)
    skill = await memory.skills.get(W, sid)
    assert sorted(traces) == list(skill.grounding)
    rows = await store.read("MATCH (s:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_STEP]->(t:SkillStep) "
                            "RETURN v.redacted AS flag, s.name AS name, v.skillMd AS md, t.tool AS tool, "
                            "t.description AS description", {})
    assert len(rows) == 2 and all(row["flag"] is redact for row in rows)
    assert ("book" in str(rows)) != redact
    assert ("reserve" in str(rows)) == redact


async def test_failing_summary_drops_only_that_proposal_and_retries(store, config):
    from support.curation_scenarios import evidence, scripted
    from support.recording import dump

    reject = True

    def redact(text):
        if reject and text == "one":
            raise RuntimeError("sensitive exception")
        return text

    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": redact})
    memory.llm.by_format["Summary"] = lambda text: (
        '{"summary":"one"}' if "a confidential" in text else '{"summary":"two"}')
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    report = await memory.flush()
    assert report.complete and report.stage("curation").dropped == {"redaction failed": 1}
    assert "sensitive exception" not in repr(report) + repr(await dump(store))
    pending = await memory.review.pending(W, kind="promotion")
    assert [p.inputs["agents"] for p in pending if p.item_kind == "fact"] == [2]
    assert [p.text for p in pending if p.item_kind == "observation"] == ["two"]
    reject = False
    assert not (await memory.flush()).stage("curation").dropped
    retried = await memory.review.pending(W, kind="promotion")
    assert sorted(p.text for p in retried if p.item_kind == "observation") == ["one", "two"]
