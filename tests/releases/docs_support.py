"""Local Git, published wheel and simulated service support for docs workflow tests."""

import json
import shutil
import sys
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.python_release import candidate
from scripts.python_release import docs_followup as docs
from scripts.python_release.evidence import git
from tests.releases.test_candidate import commit
from tests.releases.test_consumers import URL, edit, write
from tests.releases.test_consumers import package as package

TAG = "python-v0.9.0"
FEATURE = "Check the SDK version"
GUIDE = docs.ROOT + "pages/how-to/guide.adoc"
STEPS = docs.ROOT + "pages/how-to/steps.adoc"
INDEX = docs.ROOT + "pages/how-to/index.adoc"
PAGE = docs.ROOT + "pages/how-to/version.adoc"
SAMPLE = docs.ROOT + "examples/version.py"


def new_lesson(key="version", **options):
    link = f"xref:how-to/{key}.adoc[Check the version]"
    files = [
        (
            SAMPLE.replace("version.py", f"{key}.py"),
            "",
            """import neo4j_agent_memory as sdk
from pathlib import Path
from types import SimpleNamespace
def optional():
    raise RuntimeError("not part of the normal lesson")
assert "site-packages" in sdk.__file__
assert sdk.__version__ == "0.9.0"
print(sdk.__version__)
Path(__file__).with_suffix(".ran").write_text(sdk.__version__)
""",
        ),
        (
            PAGE.replace("version.adoc", f"{key}.adoc"),
            "",
            f"""= Check the version
pip install neo4j-agent-memory==0.9.0
[source,python]
----
include::example${key}.py[]
----
python {key}.py
Expected output is 0.9.0
""",
        ),
        (docs.NAV, "Start", "Start\n* " + link),
        (INDEX, "Guides", "Guides\n* " + link),
    ]
    return edit(
        key,
        SAMPLE,
        "",
        "",
        group="new",
        **options,
        feature=FEATURE,
        setup="pip install neo4j-agent-memory==0.9.0",
        command=f"python {key}.py",
        outcome="Expected output is 0.9.0",
        files=[{"path": p, "before": b, "after": a} for p, b, a in files],
    )


@pytest.fixture
def service():
    return SimpleNamespace(
        head=None,
        pushes=[],
        posts=[],
        writes=[],
        fail=False,
        expired=False,
        duplicates=1,
        workflow=docs.publish.WORKFLOW,
    )


@pytest.fixture
def release(package, tmp_path, monkeypatch, service, request):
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
            "examples/second.py": "print(0)\n",
            docs.NAV: "Start\n",
            INDEX: "Guides\n",
            GUIDE: "= Heading\nObsolete advice\nRetained text\n",
            STEPS: "= Steps\n\nCall API\nRun setup\n",
            **getattr(request, "param", {}),
        },
    )
    git("tag", TAG)
    shutil.copytree(package.root, tmp_path / "writer")
    shutil.copytree(package.root, tmp_path / "fresh")
    for key, value in {
        "GITHUB_OUTPUT": tmp_path / "out",
        "GITHUB_STEP_SUMMARY": tmp_path / "summary",
        "GITHUB_REPOSITORY_ID": 1,
        "RELEASE_TAG": TAG,
        "RUNNER_TEMP": tmp_path,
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
        if path == f"git/matching-refs/heads/docs/{TAG}":
            sha = service.head or (prs and prs[0]["head"]["sha"])
            return [{"ref": f"refs/heads/docs/{TAG}", "object": {"sha": sha}}] if sha else []
        if path.startswith("actions/artifacts?name="):
            items = []
            if (
                path.endswith("docs-intent-" + str(service.head))
                and (tmp_path / "intent.zip").exists()
            ):
                items = [
                    {"expired": service.expired, "workflow_run": {"id": 789}}
                ] * service.duplicates
            return {"total_count": len(items), "artifacts": items}
        if path in ("actions/runs/123", "actions/runs/789"):
            return {
                "path": docs.publish.WORKFLOW if path.endswith("123") else service.workflow,
                "event": "workflow_dispatch",
                "head_branch": TAG,
                "head_sha": head,
                "repository": {"id": 1},
                "head_repository": {"id": 1},
            }
        if path == "pulls":
            service.posts.append(data.copy())
            service.writes.append(("POST", data["body"]))
            if service.fail:
                raise RuntimeError("API failure")
            assert service.head and not prs
            pr = {
                "number": 123,
                "html_url": URL,
                "state": "open",
                "draft": data["draft"],
                "title": data["title"],
                "body": data["body"],
                "head": {"sha": service.head},
            }
            prs.append(pr)
            return pr
        assert path == f"pulls?base=main&head=neo4j-labs:docs/{TAG}&state=all"
        return prs

    def verified(version, expected, dist):
        assert version == "0.9.0" and expected == record["files"]
        dist.mkdir()
        shutil.copy(next(tmp_path.glob("*.whl")), dist)

    def local_git(*args):
        if args[0] == "push":
            expected = prs[0]["head"]["sha"] if prs else ""
            assert args[1] == f"--force-with-lease=refs/heads/docs/{TAG}:{expected}"
            assert args[-1] == f"HEAD:refs/heads/docs/{TAG}"
            service.head = git("rev-parse", "HEAD").strip()
            service.pushes.append(service.head)
            if prs:
                prs[0]["head"]["sha"] = service.head
            return ""
        return git(*args)

    def artifact(run_id, name):
        assert run_id == 789 and name == "docs-intent-" + service.head
        return {}, zipfile.ZipFile(tmp_path / "intent.zip")

    original = docs.subprocess.run

    def patch(command, *args, **kwargs):
        if command[0] != "gh":
            return original(command, *args, **kwargs)
        endpoint = "repos/{owner}/{repo}/pulls/123"
        assert command == ["gh", "api", endpoint, "--method", "PATCH", "--input", "-"]
        description = json.loads(kwargs["input"])["body"]
        service.writes.append(("PATCH", description))
        if service.fail:
            raise RuntimeError("API failure")
        prs[0]["body"] = description

    monkeypatch.setattr(docs.subprocess, "run", patch)
    monkeypatch.setattr(docs.publish, "artifact", artifact)
    monkeypatch.setattr(docs, "git", local_git)
    monkeypatch.setattr(docs, "api", remote)
    monkeypatch.setattr(docs.pypi, "download_verified", verified)
    monkeypatch.setattr(docs, "released_package", lambda *_: nullcontext(package))
    return directory, prs


def run(release, monkeypatch, proposals):
    directory, prs = release
    runner = Path.cwd()
    if prs:
        prepare = directory.parent / "prepare"
        shutil.copytree(runner, prepare)
        monkeypatch.chdir(prepare)
    docs.prepare(directory)
    assert FEATURE in (directory / "prompt.txt").read_text()
    context = json.loads((directory / "context.json").read_text())
    assert context["pr"] == docs.snapshot(prs[0] if prs else None)
    if prs:
        draft = directory.parent / "draft"
        shutil.copytree(directory.parent / "fresh", draft)
        monkeypatch.chdir(draft)
        monkeypatch.setattr(sys, "argv", ["docs_followup", "pins"])
        docs.main()
        for path, text in context["prior"].items():
            assert (
                Path(path).read_text()
                == text
                == git("-C", str(runner), "show", f"{prs[0]['head']['sha']}:{path}")
            )
        monkeypatch.chdir(runner)
    else:
        assert context["prior"] is None
    if proposals is not None:
        write(directory / "draft.json", json.dumps(proposals))
    edits = docs.proposals(directory)
    docs.verify(directory, context, edits)
    results = json.loads((directory / "results.json").read_text())
    monkeypatch.chdir(directory.parent / "writer")
    monkeypatch.setattr(sys, "argv", ["docs_followup", "plan"])
    docs.main()
    intent = directory / "intent.json"
    if intent.exists():
        with zipfile.ZipFile(directory.parent / "intent.zip", "w") as archive:
            archive.write(intent, intent.name)
        monkeypatch.setattr(sys, "argv", ["docs_followup", "write"])
        docs.main()
    return prs, results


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


def published_draft(release, service, monkeypatch, edits):
    """Start again from main with only the pushed commits, PR and retained artifact."""
    directory, prs = release
    runner = Path.cwd()
    run(release, monkeypatch, edits)
    (pr,) = prs
    assert "## Pending" in pr["body"]
    service.writes.clear()
    service.pushes.clear()
    writer = Path.cwd()
    runner.rename(directory.parent / "initial")
    shutil.copytree(directory.parent / "fresh", runner)
    monkeypatch.chdir(runner)
    git("fetch", str(writer), f"HEAD:refs/remotes/origin/docs/{TAG}")
    writer.rename(directory.parent / "published")
    shutil.copytree(directory.parent / "fresh", writer)
    fresh_directory(directory)
    return pr


def interrupt(release, service, monkeypatch, update):
    directory, _ = release
    if update:
        published_draft(release, service, monkeypatch, [])
    service.fail = True
    with pytest.raises(RuntimeError, match="API failure"):
        run(release, monkeypatch, [new_lesson()])
    service.fail = False
    assert len(service.writes) == len(service.pushes) == 1
    monkeypatch.chdir(directory.parent / "fresh")


def fresh_directory(directory):
    # A new runner sees only the publisher record, remote PR/ref and uploaded artifact.
    record = (directory / "publisher/record.json").read_text()
    shutil.rmtree(directory)
    write(directory / "publisher/record.json", record)


def retry(release, monkeypatch, *, resume=False):
    directory, _ = release
    fresh_directory(directory)
    docs.prepare(directory)
    assert not (directory / "context.json").exists()
    assert not (directory / "prompt.txt").exists()
    assert (directory / "intent.json").exists() == resume
    if resume:
        intent = json.loads((directory / "intent.json").read_text())
        if intent["previous"]:
            (pr,) = release[1]
            assert pr["head"]["sha"] == intent["head"] != intent["previous"]["head"]
            first, body = pr["body"].split("\n", 1)
            assert first == docs.marker(intent["previous"]["head"], body)
        else:
            assert not release[1]
        monkeypatch.setattr(sys, "argv", ["docs_followup", "resume"])
        docs.main()
