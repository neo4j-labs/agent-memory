"""Run both release paths with local Git, mocked GitHub and scripted Codex responses."""

import io
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.python_release import editorial, prepare
from scripts.python_release.candidate import NOTES, RECORD, check, digest, read
from scripts.python_release.evidence import CHANGELOG, git

from . import test_candidate
from .test_candidate import commit, response, snapshot

repository = test_candidate.repository
history = test_candidate.history

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / ".agents/skills/python-release/SKILL.md"
WORKFLOW = ROOT / ".github/workflows/prepare-python.yml"


@pytest.fixture
def github(history, monkeypatch):
    git("switch", "--detach")
    git("remote", "add", "origin", ".")
    prs = []
    calls = []
    original = subprocess.check_output
    mixed = history["changes"][0]
    merged = {
        "merged_at": "2026-10-23",
        "merge_commit_sha": mixed["sha"],
        "user": {"login": mixed["author"]},
        "number": mixed["pr"],
        "title": mixed["title"],
        "body": mixed["body"],
    }

    def github_api(args, **kwargs):
        if args[0] == "git":
            return original(args, **kwargs)
        if prs:
            prs[0]["head"] = {
                "repo": {"full_name": prepare.PROJECT},
                "sha": git("rev-parse", prepare.REF).strip(),
            }
        assert args[:2] == ["gh", "api"]
        if "--paginate" in args:
            assert args[args.index("-H") + 1] == "X-GitHub-Api-Version: 2022-11-28"
            assert "--slurp" in args
            if "state=closed" in args[-1]:
                return json.dumps([[], [merged]])
            assert "head=neo4j-labs:release/python" in args[-1]
            return json.dumps([prs])
        payload = json.loads(kwargs["input"])
        calls.append(payload)
        if "--method" in args and "POST" in args:
            assert not prs
            assert payload["base"] == "main" and payload["head"] == "release/python"
            prs.append({"state": "open", "number": 42, "merged_at": None})
        else:
            assert "PATCH" in args and args[2].endswith("/pulls/42")
        prs[0].update(payload)
        return '{"html_url":"https://github.com/neo4j-labs/agent-memory/pull/42"}'

    monkeypatch.setattr(subprocess, "check_output", github_api)
    monkeypatch.setattr(
        prepare,
        "urlopen",
        lambda *_args, **_kwargs: io.BytesIO(
            b'{"releases":{"0.8.0":[{}],"0.9.0":[],"1.1.0":[{}]}}'
        ),
    )
    return calls


def run(monkeypatch, command, directory, *flags):
    monkeypatch.setattr("sys.argv", ["prepare", command, str(directory), *flags])
    prepare.main()


def test_entry_points():
    skill = SKILL.read_text()
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert "$python-release prepare" in skill
    assert "version" in workflow[True]["workflow_dispatch"]["inputs"]
    draft, writer = workflow["jobs"]["draft"], workflow["jobs"]["prepare"]
    assert writer["needs"] == ["evidence", "draft"] and "!cancelled()" in writer["if"]
    assert draft["needs"] == ["evidence", "summarize"] and "!cancelled()" in draft["if"]
    for name, job in workflow["jobs"].items():
        assert "refs/heads/main" in job["if"]
        if name != "prepare":
            assert set(job["permissions"].values()) == {"read"}
    summary = workflow["jobs"]["summarize"]
    assert "needs.evidence.outputs.batches != '[]'" in summary["if"]
    assert "fromJSON(needs.evidence.outputs.batches" in summary["strategy"]["matrix"]["index"]
    action = next(s for s in summary["steps"] if "openai/codex-action" in s.get("uses", ""))
    assert action["with"]["sandbox"] == "read-only"
    assert "summary-schema.json" in action["with"]["output-schema-file"]
    assert "DRAFT_FAILURE" in str(writer)
    assert 'cat "$work/preview.md" >> "$GITHUB_STEP_SUMMARY"' in str(writer["steps"][-1]["run"])
    assert writer["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert "OPENAI_API_KEY" not in str(writer)
    assert "id-token" not in str(workflow) and "environment" not in str(workflow)
    codex = next(s for s in draft["steps"] if "openai/codex-action" in s.get("uses", ""))
    assert codex["with"]["output-schema-file"].endswith("/schema.json")
    assert codex["with"]["sandbox"] == "read-only"
    for command in ("prompt", "combine", "review", "submit"):
        assert f"scripts.python_release.prepare {command}" in skill
        assert f"scripts.python_release.prepare {command}" in str(workflow)


def test_interactive_and_actions_refresh(history, github, tmp_path, monkeypatch):
    work = tmp_path / "local"
    run(monkeypatch, "prompt", work)
    assert (work / "prompt.txt").read_text() == editorial.prompt(history)
    assert json.loads((work / "schema.json").read_text()) == editorial.schema()
    draft = json.dumps(response(history))
    (work / "draft.json").write_text(draft)
    run(monkeypatch, "review", work)
    local = (work / "preview.md").read_text()
    assert "Recommended 0.9.0" in local and "Check scope." in local
    assert not github
    for path in (NOTES, CHANGELOG):
        Path(path).write_text(read(path).replace("New API.", "Edited by maintainer."))
    run(monkeypatch, "review", work)
    run(monkeypatch, "submit", work)
    assert github[0]["body"].startswith(f"<!-- python-release:{digest(read(RECORD))} -->")
    assert "Edited by maintainer." in github[0]["body"]
    commit("Review on GitHub", {NOTES: read(NOTES).replace("Parse files.", "Parse CSV.")})
    git("push", "origin", f"HEAD:{prepare.REF}")
    git("switch", "--detach", history["base_sha"])
    hosted = tmp_path / "action"
    run(monkeypatch, "prompt", hosted)
    (hosted / "draft.json").write_text(draft)
    run(monkeypatch, "review", hosted, "--version", "1.0.0")
    run(monkeypatch, "submit", hosted)
    assert len(github) == 2
    assert github[-1]["title"] == "Release Python 1.0.0"
    assert "Recommended 0.9.0" in github[-1]["body"] and "Parse CSV." in github[-1]["body"]
    assert "Edited by maintainer." in read(CHANGELOG)
    assert "==1.0.0" in read(NOTES)
    assert git("rev-parse", "HEAD^").strip() == history["base_sha"]


@pytest.mark.parametrize("draft", [None, "not JSON", '{"path":"other"}', "unsupported"])
def test_actions_fallback(history, github, monkeypatch, tmp_path, draft):
    if draft == "unsupported":
        bad = response(history)
        bad["changelog"][0]["evidence"] = ["https://example.org"]
        draft = json.dumps(bad)
    if draft is not None:
        (tmp_path / "draft.json").write_text(draft)
    run(monkeypatch, "review", tmp_path, "--version", "")
    assert json.loads(read(RECORD))["draft"] is None
    assert "Fallback" in (tmp_path / "preview.md").read_text()
    run(monkeypatch, "submit", tmp_path)
    assert github[0]["title"] == "Release Python 0.9.0"
    assert "Recommended 0.9.0" in github[0]["body"]
    assert "Fallback" in github[0]["body"] and "- [ ] Check breaking changes" in github[0]["body"]
    assert history["unreleased"] in read(CHANGELOG)


def test_unencodable_generated_release_draft_uses_changelog_fallback(
    history, github, monkeypatch, tmp_path
):
    draft = response(history)
    draft["changelog"][0]["text"] = "Invalid \ud800 generated text."
    (tmp_path / "draft.json").write_text(json.dumps(draft))
    run(monkeypatch, "review", tmp_path)
    record = json.loads(read(RECORD))
    assert record["draft"] is None
    assert history["unreleased"] in read(CHANGELOG)
    assert "Fallback" in (tmp_path / "preview.md").read_text()


@pytest.mark.parametrize(
    "retry, edited",
    [
        pytest.param(None, (), id="missing"),
        pytest.param("not JSON", (), id="neither"),
        pytest.param("not JSON", (NOTES,), id="notes-only"),
        pytest.param("{}", (CHANGELOG,), id="changelog-only"),
        pytest.param(None, (CHANGELOG, NOTES), id="both"),
    ],
)
def test_failed_redraft_updates_existing_pr(history, github, monkeypatch, tmp_path, retry, edited):
    first = tmp_path / "first"
    run(monkeypatch, "prompt", first)
    (first / "draft.json").write_text(json.dumps(response(history)))
    run(monkeypatch, "review", first)
    run(monkeypatch, "submit", first)
    assert "Fallback" not in github[0]["body"]
    assert "New parser." in read(CHANGELOG)

    if edited:
        edits = {
            NOTES: read(NOTES).replace("Parse files.", "Parse CSV."),
            CHANGELOG: read(CHANGELOG).replace("New parser.", "New CSV parser."),
        }
        commit("Edit release prose", {path: edits[path] for path in edited})
        git("push", "origin", f"HEAD:{prepare.REF}")
    if retry is not None:
        (tmp_path / "draft.json").write_text(retry)
    git("switch", "--detach", history["base_sha"])
    run(monkeypatch, "review", tmp_path)
    record = json.loads(read(RECORD))
    assert record["base_sha"] == history["base_sha"]
    assert record["draft"] is None
    assert record["manual_notes"] == (NOTES in edited)
    assert record["manual_changelog"] == (CHANGELOG in edited)
    assert ("New CSV parser." if CHANGELOG in edited else history["unreleased"]) in read(CHANGELOG)
    assert ("Parse CSV." if NOTES in edited else "Feature 0") in read(NOTES)
    preview = (tmp_path / "preview.md").read_text()
    assert "Fallback" in preview
    assert ("Maintainer edits preserved" in preview) == bool(edited)
    run(monkeypatch, "submit", tmp_path)
    assert len(github) == 2
    assert preview in github[1]["body"] and "- [ ] Check breaking changes" in github[1]["body"]

    git("switch", "--detach", history["base_sha"])
    recovered = tmp_path / "recovered"
    run(monkeypatch, "prompt", recovered)
    draft = response(history)
    draft["changelog"][0]["text"] = "Added a file parser."
    draft["highlights"][0]["text"] = "Read files."
    source = history["changes"][1]["url"]
    draft["major_features"] = [{"text": "Document parsing fixes.", "evidence": [source]}]
    (recovered / "draft.json").write_text(json.dumps(draft))
    run(monkeypatch, "review", recovered, "--version", "1.0.0")
    record = json.loads(read(RECORD))
    assert record["base_sha"] == history["base_sha"]
    assert record["draft"] == draft
    assert ("New CSV parser." if CHANGELOG in edited else "Added a file parser.") in read(CHANGELOG)
    assert ("Parse CSV." if NOTES in edited else "Read files.") in read(NOTES)
    assert "Feature 0" not in read(CHANGELOG) and "Feature 0" not in read(NOTES)
    assert "==1.0.0" in read(NOTES) and "Ada, Grace" in read(NOTES)
    preview = (recovered / "preview.md").read_text()
    assert "Fallback" not in preview
    assert ("Maintainer edits preserved" in preview) == bool(edited)
    assert f"Document parsing fixes. [source]({source})" in preview
    run(monkeypatch, "submit", recovered)
    assert len(github) == 3
    assert preview in github[-1]["body"]
    assert github[-1]["title"] == "Release Python 1.0.0"


def test_reject_changed_paths_and_concurrent_updates(github, monkeypatch, tmp_path):
    run(monkeypatch, "review", tmp_path)
    other = Path("other")
    other.write_text("unreviewed")
    with pytest.raises(ValueError, match="paths"):
        run(monkeypatch, "submit", tmp_path)
    other.unlink()
    git("branch", prepare.BRANCH)
    with pytest.raises(ValueError, match="changed"):
        run(monkeypatch, "submit", tmp_path)
    assert not github


@pytest.mark.parametrize("failure", ["validation", "state"])
def test_review_rollback(history, github, monkeypatch, tmp_path, failure):
    first = tmp_path / "first"
    run(monkeypatch, "prompt", first)
    (first / "draft.json").write_text(json.dumps(response(history)))
    run(monkeypatch, "review", first)
    run(monkeypatch, "submit", first)
    head = commit("Review edits", {NOTES: read(NOTES).replace("Parse files.", "Parse CSV.")})
    git("branch", "-f", prepare.BRANCH, head)
    git("switch", "--detach", history["base_sha"])
    before = snapshot()
    work = tmp_path / "refresh"
    if failure == "validation":
        evidence = prepare.evidence

        def invalid_change():
            data = evidence()
            data["changes"][0]["sha"] = "0" * 40
            return data

        monkeypatch.setattr(prepare, "evidence", invalid_change)
        with pytest.raises(ValueError, match="unsupported change evidence"):
            run(monkeypatch, "review", work)
        monkeypatch.setattr(prepare, "evidence", evidence)
    else:
        replace = Path.replace

        def fail_state(path, target):
            if target == work / "state.json":
                monkeypatch.setattr(Path, "replace", replace)
                assert "Parse CSV." in (work / "preview.md").read_text()
                raise OSError("failed saving state")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_state)
        with pytest.raises(OSError, match="failed saving state"):
            run(monkeypatch, "review", work)
    assert snapshot() == before
    assert not list(work.iterdir())
    assert git("rev-parse", prepare.REF).strip() == head
    assert len(github) == 1
    run(monkeypatch, "review", work, "--version", "1.0.0")
    record = check(history["base_sha"], "1.0.0")
    assert record["manual_notes"] and not record["manual_changelog"]
    assert "Parse CSV." in read(NOTES)
    assert editorial.preview(record, read(NOTES)) == (work / "preview.md").read_text()


def test_validation_diagnostic_reaches_annotation_summary_and_pr(
    history, github, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    draft = response(history)
    draft["changelog"] *= 6
    draft["changelog"][10] = dict(draft["changelog"][10], text="[untrusted](somewhere)")
    (tmp_path / "draft.json").write_text(json.dumps(draft))
    run(monkeypatch, "review", tmp_path)
    diagnostic = "changelog entry 11 has square brackets outside a closed inline code span."
    record = check(history["base_sha"])
    assert record["fallback"] == "invalid" and record["draft_error"] == diagnostic
    warning = capsys.readouterr().err
    assert "::warning::" in warning
    run(monkeypatch, "submit", tmp_path)
    for surface in (warning, (tmp_path / "preview.md").read_text(), github[0]["body"]):
        assert diagnostic in surface and "untrusted" not in surface
