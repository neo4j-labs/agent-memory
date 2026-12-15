"""Exercise both Codex paths without network access or model calls."""

import json

import pytest

from scripts.python_release import docs_followup as docs
from scripts.python_release import editorial, prepare
from scripts.python_release import prompt_batches as prompts
from scripts.python_release.candidate import RECORD, read

from . import test_prepare

history = test_prepare.history
repository = test_prepare.repository
github = test_prepare.github
run = test_prepare.run


def oversized(history):
    first, second = history["changes"]
    # A file exceeds a whole batch after JSON escaping. Keep a late public API change.
    patch = '+"escape \\ \u2603"\n' * 71000
    diff = (
        f"commit {first['sha']}\ndiff --git a/tests/a b/tests/a\n{patch}"
        f"commit {second['sha']}\ndiff --git a/src/api.py b/src/api.py\n+def public():\n"
    )
    return dict(history, diff=diff)


def summaries(work, data):
    indices = json.loads((work / "batches.json").read_text())
    assert 1 < len(indices) <= prompts.MAX_BATCHES
    assert not (work / "prompt.txt").exists()
    patches = {}
    for i in indices:
        prompt = (work / f"batch-{i}.txt").read_text()
        assert len(prompt) <= prompts.MAX_PROMPT < 1048576
        parts = json.loads(prompt.removeprefix(prompts.SUMMARIZE))
        for part in parts:
            url = part["url"]
            patches[url] = patches.get(url, "") + part["diff"]
        findings = [
            {"url": url, "text": f"Batch {i} findings."}
            for url in sorted({p["url"] for p in parts})
        ]
        (work / f"summary-{i}.json").write_text(json.dumps({"findings": findings}))
    assert (
        "".join(f"commit {c['sha']}\n" + patches[c["url"]] for c in data["changes"]) == data["diff"]
    )
    return indices


def test_one_long_line_fits_without_exhausting_the_call_budget(history, tmp_path):
    first, second = history["changes"]
    data = dict(
        history,
        diff=(
            f"commit {first['sha']}\ndiff --git a/src/a b/src/a\n+"
            + "x" * 1_445_517
            + f"\ncommit {second['sha']}\ndiff --git a/src/b b/src/b\n+last"
        ),
    )
    indices = prompts.write_prompts(tmp_path, data)
    assert len(indices) == 6
    (tmp_path / "batches.json").write_text(json.dumps(indices))
    summaries(tmp_path, data)


def test_large_history_reaches_final_review(history, github, monkeypatch, tmp_path):
    data = oversized(history)
    assert len(editorial.prompt(data)) > 1048576
    monkeypatch.setattr(prepare, "evidence", lambda: data)
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    run(monkeypatch, "prompt", tmp_path)
    indices = summaries(tmp_path, data)
    assert output.read_text() == f"batches={json.dumps(indices)}\n"
    run(monkeypatch, "combine", tmp_path)
    prompt = (tmp_path / "prompt.txt").read_text()
    assert len(prompt) <= prompts.MAX_PROMPT
    evidence = json.loads(prompt.split("\nEvidence\n")[1])
    assert evidence["unreleased"] == data["unreleased"]
    assert evidence["changes"] == data["changes"]
    assert "diff" not in evidence and len(evidence["diff_summaries"]) == len(indices)
    (tmp_path / "draft.json").write_text(json.dumps(test_prepare.response(data)))
    run(monkeypatch, "review", tmp_path)
    run(monkeypatch, "submit", tmp_path)
    assert "Parse files." in github[0]["body"] and "Fallback" not in github[0]["body"]


@pytest.mark.parametrize("problem", ["missing", "unknown", "omitted", "huge", "invalid"])
def test_never_synthesize_partial_summaries(history, tmp_path, monkeypatch, problem):
    data = oversized(history)
    monkeypatch.setattr(prepare, "evidence", lambda: data)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    run(monkeypatch, "prompt", tmp_path)
    summaries(tmp_path, data)
    path = tmp_path / "summary-0.json"
    result = json.loads(path.read_text())
    if problem == "missing":
        path.unlink()
    else:
        if problem == "unknown":
            result["findings"][0]["url"] = history["changes"][1]["url"]
        if problem == "omitted":
            result["findings"] = []
        if problem == "huge":
            result["findings"][0]["text"] = "x" * prompts.MAX_SUMMARY
        if problem == "invalid":
            result["findings"] = [None]
        path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        run(monkeypatch, "combine", tmp_path)
    assert not (tmp_path / "prompt.txt").exists()


@pytest.mark.parametrize("field", ["diff", "unreleased"])
def test_budget_fallback_before_model_calls(history, monkeypatch, tmp_path, field):
    data = oversized(history)
    if field == "diff":
        monkeypatch.setattr(prompts, "MAX_BATCHES", 1)
    else:
        data[field] = "x" * prompts.MAX_PROMPT
    monkeypatch.setattr(prepare, "evidence", lambda: data)
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    run(monkeypatch, "prompt", tmp_path)
    assert output.read_text() == "failure=budget\n"
    assert not (tmp_path / "prompt.txt").exists()
    assert not (tmp_path / "batches.json").exists()


@pytest.mark.parametrize("reason", ["key", "batch", "codex", "budget", "download", "invalid"])
def test_fallback_reason_visible_in_summary_and_pr(github, tmp_path, monkeypatch, capsys, reason):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("DRAFT_FAILURE", reason if reason != "invalid" else "download")
    if reason == "invalid":
        (tmp_path / "draft.json").write_text('{"invalid":true}')
    run(monkeypatch, "review", tmp_path)
    assert "::warning::" + editorial.FALLBACK[reason] in capsys.readouterr().err
    assert json.loads(read(RECORD))["fallback"] == reason
    run(monkeypatch, "submit", tmp_path)
    preview = (tmp_path / "preview.md").read_text()
    assert "[!WARNING]" in preview and editorial.FALLBACK[reason] in preview
    assert preview in github[0]["body"]


def test_docs_oversize_preserves_tag_and_points_to_reviewed_evidence():
    evidence = {
        "tag": "python-v0.9.0",
        "previous_tag": "python-v0.8.0",
        "changes": ["https://example.org/123"] * 12000,
        "features": [{"text": "New feature"}],
    }
    prompt = prompts.docs_prompt(docs.PROMPT, evidence)
    assert len(prompt) <= prompts.MAX_PROMPT
    assert "untrusted data" in prompt and "git show" in prompt and RECORD in prompt
    assert "python-v0.9.0" in prompt and "python-v0.8.0" in prompt
    assert "major_features" in prompt and len(evidence["changes"]) == 12000
