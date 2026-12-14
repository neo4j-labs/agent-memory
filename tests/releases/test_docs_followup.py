"""Rehearse docs drafting on local checkouts with a fixture wheel and simulated services."""

import json
import shutil
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from scripts.python_release import candidate
from scripts.python_release import docs_followup as docs
from scripts.python_release.evidence import git
from tests.releases.test_candidate import commit
from tests.releases.test_consumers import package as package
from tests.releases.test_consumers import write

TAG = "python-v0.9.0"
URL = "https://github.com/neo4j-labs/agent-memory/pull/33"
FEATURE = "Check the SDK version"
INDEX = docs.ROOT + "pages/how-to/index.adoc"
PAGE = docs.ROOT + "pages/how-to/version.adoc"
SAMPLE = docs.ROOT + "examples/version.py"


def edit(key, path, before, after, **options):
    return {
        "id": key,
        "summary": "Explain " + key,
        "group": "existing",
        "evidence": [URL],
        "files": [{"path": path, "before": before, "after": after}],
        **options,
    }


def new_lesson():
    link = "xref:how-to/version.adoc[Check the version]"
    files = [
        (
            SAMPLE,
            "",
            """import neo4j_agent_memory as sdk
from pathlib import Path
assert "site-packages" in sdk.__file__
assert sdk.__version__ == "0.9.0"
print(sdk.__version__)
Path(__file__).with_suffix(".ran").write_text(sdk.__version__)
""",
        ),
        (
            PAGE,
            "",
            """= Check the version
pip install neo4j-agent-memory==0.9.0
include::example$version.py[]
python version.py
Expected output is 0.9.0
""",
        ),
        (docs.NAV, "Start", "Start\n* " + link),
        (INDEX, "Guides", "Guides\n* " + link),
    ]
    return edit(
        "version",
        SAMPLE,
        "",
        "",
        group="new",
        feature=FEATURE,
        setup="pip install neo4j-agent-memory==0.9.0",
        command="python version.py",
        outcome="Expected output is 0.9.0",
        files=[{"path": p, "before": b, "after": a} for p, b, a in files],
    )


@pytest.fixture
def release(package, tmp_path, monkeypatch):
    directory = tmp_path / "followup"
    monkeypatch.chdir(package.root)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "Maintainer")
    git("config", "user.email", "maintainer@example.org")
    git("config", "commit.gpgsign", "false")
    reviewed = {
        "version": "0.9.0",
        "previous_tag": "python-v0.8.0",
        "changes": [{"url": URL}],
        "draft": {"major_features": [{"text": FEATURE, "evidence": [URL]}]},
    }
    head = commit(
        "release",
        {
            candidate.RECORD: json.dumps(reviewed),
            candidate.NOTES: "Reviewed\n",
            "README.md": "pip install neo4j-agent-memory==0.8.0\nold API\n",
            "examples/demo.py": "raise RuntimeError('old call')\n",
            docs.NAV: "Start\n",
            INDEX: "Guides\n",
        },
    )
    git("tag", TAG)
    shutil.copytree(package.root, tmp_path / "writer")
    for key, value in {
        "GITHUB_OUTPUT": tmp_path / "out",
        "GITHUB_STEP_SUMMARY": tmp_path / "summary",
        "GITHUB_REPOSITORY_ID": 1,
        "RELEASE_TAG": TAG,
        "RELEASE_RUN": 123,
    }.items():
        monkeypatch.setenv(key, str(value))
    record = {
        "version": "0.9.0",
        "tag": TAG,
        "sha": head,
        "pr": 4,
        "run_id": "123",
        "notes_sha256": candidate.digest("Reviewed\n"),
        "files": dict.fromkeys(docs.pypi.filenames("0.9.0"), "a" * 64),
    }
    write(directory / "publisher/record.json", json.dumps(record))
    prs = []

    def remote(path, data=None):
        if path == "actions/runs/123":
            return {
                "path": ".github/workflows/publish-python.yml",
                "event": "workflow_dispatch",
                "head_branch": TAG,
                "head_sha": head,
                "repository": {"id": 1},
                "head_repository": {"id": 1},
            }
        if path == "pulls":
            prs.append(data)
            return {"html_url": URL}
        assert path == f"pulls?base=main&head=neo4j-labs:docs/{TAG}&state=all"
        return prs

    def verified(version, expected, dist):
        assert version == "0.9.0" and expected == record["files"]
        dist.mkdir()
        shutil.copy(next(tmp_path.glob("*.whl")), dist)

    def local_git(*args):
        if args[0] == "push":
            assert args[1].startswith(f"--force-with-lease=refs/heads/docs/{TAG}:")
            assert args[-1] == f"HEAD:refs/heads/docs/{TAG}"
            return ""
        return git(*args)

    monkeypatch.setattr(docs, "git", local_git)
    monkeypatch.setattr(docs, "api", remote)
    monkeypatch.setattr(docs.pypi, "download_verified", verified)
    monkeypatch.setattr(docs, "released_package", lambda *_: nullcontext(package))
    return directory, prs


def run(release, monkeypatch, proposals):
    directory, prs = release
    docs.prepare(directory)
    assert FEATURE in (directory / "prompt.txt").read_text()
    context = json.loads((directory / "context.json").read_text())
    if proposals is not None:
        write(directory / "draft.json", json.dumps(proposals))
    edits = docs.proposals(directory)
    docs.verify(directory, context, edits)
    results = json.loads((directory / "results.json").read_text())
    monkeypatch.chdir(directory.parent / "writer")
    docs.write_pr(context, edits, results)
    return prs, results


def test_release_pr_runs_only_verified_edits(release, monkeypatch):
    root = Path.cwd()
    prs, results = run(
        release,
        monkeypatch,
        [
            new_lesson(),
            edit("repair", "README.md", "old API", "released API"),
            edit(
                "calls",
                "examples/demo.py",
                "raise RuntimeError('old call')",
                "import neo4j_agent_memory",
            ),
            edit(
                "cloud",
                "examples/demo.py",
                "import neo4j_agent_memory",
                "connect()",
                requires=["MISSING_CLOUD_SERVICE"],
            ),
            edit("instructions", "README.md", "released API", "run cloud", depends_on=["cloud"]),
            edit("broken", "README.md", "released API", "bad", evidence=["invented"]),
            edit("unsafe", "tests/docs/test_runtime.py", "test_release", "noop"),
        ],
    )
    assert (root / SAMPLE).with_suffix(".ran").read_text() == "0.9.0"
    assert not Path(SAMPLE).with_suffix(".ran").exists()
    assert results["cloud"]["status"] == results["instructions"]["status"] == "unavailable"
    assert results["broken"]["status"] == results["unsafe"]["status"] == "invalid"
    assert Path("README.md").read_text() == "pip install neo4j-agent-memory==0.9.0\nreleased API\n"
    assert Path(PAGE).exists() and "xref:how-to/version.adoc" in Path(docs.NAV).read_text()
    assert git("log", "--reverse", "--format=%s", f"{TAG}..HEAD").splitlines() == [
        f"{TAG}: {title}" for title in docs.GROUPS.values()
    ]
    assert "old API" in git("show", "HEAD~2:README.md")
    (pr,) = prs
    assert pr["base"] == "main" and pr["draft"] and pr["head"] == f"docs/{TAG}"
    assert all(
        text in pr["body"]
        for text in (
            URL,
            TAG,
            "pypi.org",
            "MISSING_CLOUD_SERVICE",
            "examples/demo.py",
            "rerun",
            "instructions",
        )
    )
    assert pr["body"].count("Passed") == 4


def test_failed_program_omits_its_page_and_links(release, monkeypatch):
    lesson = new_lesson()
    lesson["files"][0]["after"] = "raise RuntimeError('failed at runtime')"
    prs, results = run(release, monkeypatch, [lesson])
    assert results["version"]["status"] == "failed"
    assert not Path(PAGE).exists() and not Path(SAMPLE).exists()
    assert "failed at runtime" in prs[0]["body"]
    assert git("diff", "--name-only", TAG).strip() == "README.md"


def test_no_model_keeps_pins(release, monkeypatch):
    prs, _ = run(release, monkeypatch, None)
    assert "Codex unavailable" in prs[0]["body"]
    assert git("log", "-1", "--format=%s").strip() == f"{TAG}: Version updates"


def test_empty_summary(release, monkeypatch):
    monkeypatch.setattr(docs, "update_pins", lambda *_: [])
    prs, _ = run(release, monkeypatch, [])
    assert not prs
    report = (release[0].parent / "summary").read_text()
    assert "No verified changes" in report and FEATURE in report


def pending():
    sha = "a" * 40
    body = "## Pending\n\nRetry"
    return {
        "state": "open",
        "number": 123,
        "head": {"sha": sha},
        "draft": True,
        "body": docs.marker(sha, body) + "\n" + body,
        "html_url": URL,
    }


@pytest.mark.parametrize(
    "changed",
    [
        {"head": {"sha": "b" * 40}},
        {"body": "Edited review"},
        {"merged_at": "yesterday", "state": "closed"},
    ],
)
def test_preserve_human_edits_and_merged_pr(release, changed):
    directory, prs = release
    prs.append(dict(pending(), **changed))
    docs.prepare(directory)
    assert URL in (directory.parent / "summary").read_text()
    assert not (directory / "context.json").exists()


def test_refresh_unedited_pending_pr(release, monkeypatch):
    directory, prs = release
    prs.append(pending())
    patch = []
    original = docs.subprocess.run

    def fake(command, *args, **kwargs):
        if command[0] == "gh":
            patch.append(command)
            return
        return original(command, *args, **kwargs)

    monkeypatch.setattr(docs.subprocess, "run", fake)
    run(release, monkeypatch, [new_lesson()])
    assert len(prs) == 1 and len(patch) == 1 and "PATCH" in patch[0]
    assert "New material" in patch[0][-1] and "## Pending" not in patch[0][-1]


def test_wrong_release_fails_before_drafting(release, monkeypatch):
    monkeypatch.setenv("RELEASE_TAG", "python-v0.8.0")
    with pytest.raises(ValueError, match="mismatch"):
        docs.prepare(release[0])


def test_workflow_isolates_credentials():
    path = Path(__file__).parents[2] / ".github/workflows/docs-python.yml"
    workflow = yaml.safe_load(path.read_text())
    assert workflow["permissions"] == {}
    jobs = workflow["jobs"]
    download = next(
        step["with"]
        for step in jobs["prepare"]["steps"]
        if "download-artifact" in step.get("uses", "")
    )
    assert download["path"].endswith("/followup/publisher")
    assert download["name"] == "python-release-${{ inputs.tag }}"
    assert "openai/codex-action" in str(jobs["draft"])
    for name, job in jobs.items():
        assert "id-token" not in job["permissions"] and "environment" not in job
        assert ("OPENAI_API_KEY" in str(job)) == (name == "draft")
        assert ("write" in job["permissions"].values()) == (name == "write")
    assert "needs.verify.result == 'success'" in jobs["write"]["if"]
