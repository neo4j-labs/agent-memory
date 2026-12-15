"""Rehearse docs drafting on local checkouts with a fixture wheel and simulated services."""

import json
import shutil
import sys
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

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
        writes=[],
        fail=False,
        expired=False,
        duplicates=1,
        workflow=docs.publish.WORKFLOW,
    )


@pytest.fixture
def release(package, tmp_path, monkeypatch, service):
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
            service.writes.append(("POST", data["body"]))
            if service.fail:
                raise RuntimeError("API failure")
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
        assert "PATCH" in command and command[-3].endswith("/pulls/123")
        description = command[-1].removeprefix("body=")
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
    assert results["version"]["status"] == "passed"
    assert "run " + SAMPLE in results["version"]["checks"]
    assert "[source,python]\n----\ninclude::example$version.py[]\n----" in Path(PAGE).read_text()
    for path in (PAGE, SAMPLE, docs.NAV, INDEX):
        assert git("show", f"HEAD:{path}") == (root / path).read_text()
    for path in (docs.NAV, INDEX):
        assert "xref:how-to/version.adoc" in Path(path).read_text()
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


@pytest.mark.parametrize(
    ("target", "diagnostic"),
    [
        ("missing.py[]", "missing.py"),
        ("version.py[tag=absent]", "Missing example tags"),
        ("copy.py[]", "copy.py"),
    ],
    ids=["missing", "invalid-tag", "unverified"],
)
def test_unverified_listing_omits_lesson(release, monkeypatch, target, diagnostic):
    lesson = new_lesson()
    # An identical program under another path was never run.
    write(Path(SAMPLE).with_name("copy.py"), lesson["files"][0]["after"])
    lesson["files"][1]["after"] += f"[source,python]\n----\ninclude::example${target}\n----\n"
    prs, results = run(release, monkeypatch, [lesson])
    assert results["version"]["status"] == "unavailable"
    assert diagnostic in prs[0]["body"]
    assert not Path(PAGE).exists() and not Path(SAMPLE).exists()
    assert git("diff", "--name-only", TAG).strip() == "README.md"


def test_final_lesson_failure_keeps_independent_edits(release, monkeypatch):
    verified = Path.cwd()
    lesson = new_lesson()
    program = lesson["files"][0]
    program["after"] = program["after"].replace(
        "print(sdk.__version__)",
        'if Path(__file__).with_suffix(".ran").exists(): raise RuntimeError("second run failed")',
    )
    instructions = new_lesson("instructions", depends_on=["version"])
    instructions["files"].append(
        {"path": "README.md", "before": "released API", "after": "run version.py"}
    )
    anchored = new_lesson("anchored")
    anchor = "xref:how-to/version.adoc[Check the version]"
    anchored["files"][2]["before"] = anchor
    anchored["files"][2]["after"] = anchor + "\n* xref:how-to/anchored.adoc[Next]"
    prs, results = run(
        release,
        monkeypatch,
        [
            edit("clarify", "README.md", "old API", "released API"),
            lesson,
            instructions,
            new_lesson("dependent", depends_on=["instructions"]),
            new_lesson("independent"),
            anchored,
        ],
    )
    assert (verified / SAMPLE).with_suffix(".ran").is_file()
    assert results["version"]["status"] == "failed"
    assert results["instructions"]["status"] == results["dependent"]["status"] == "unavailable"
    assert results["anchored"]["status"] == "invalid"
    assert "second run failed" in prs[0]["body"]
    assert "second run failed" in (release[0].parent / "summary").read_text()
    assert "run " + SAMPLE not in results["clarify"]["checks"]
    assert git("show", "HEAD~2:README.md") == "pip install neo4j-agent-memory==0.9.0\nold API\n"
    assert git("show", "HEAD:README.md") == "pip install neo4j-agent-memory==0.9.0\nreleased API\n"
    for part in new_lesson("independent")["files"]:
        path = part["path"]
        assert git("show", f"HEAD:{path}") == (verified / path).read_text()
    assert (verified / "README.md").read_text() == git("show", "HEAD:README.md")
    for root in (verified, Path.cwd()):
        assert not (root / PAGE).exists() and not (root / SAMPLE).exists()
        for path in (INDEX, docs.NAV):
            text = (root / path).read_text()
            assert text.count("xref:") == 1 and "how-to/independent.adoc" in text


@pytest.mark.parametrize(
    ("path", "before", "block"),
    [
        ("README.md", "old API", "```python\n{}\n```"),
        (INDEX, "Guides", "[source,python]\n----\n{}\n----"),
    ],
    ids=["markdown", "asciidoc"],
)
@pytest.mark.parametrize("matching", [False, True], ids=["missing-helper", "matching"])
def test_final_snippet_matches_retained_program(
    release, monkeypatch, path, before, block, matching
):
    verified = Path.cwd()
    program = "examples/demo.py"
    code = "def helper(): return 1\nprint(helper())"
    snippet = edit("snippet", path, before, block.format(code))
    snippet["files"].append(
        {"path": program, "before": "raise RuntimeError('old call')", "after": code}
    )
    updated = code.replace("return 1", "return 2") if matching else "print(1)"
    revise = edit("revise", program, code, updated)
    if matching:
        revise["files"].append({"path": path, "before": code, "after": updated})
    prs, results = run(
        release,
        monkeypatch,
        [snippet, revise, edit("independent", docs.NAV, "Start", "Getting started")],
    )
    for name in (path, program, docs.NAV):
        assert git("show", f"HEAD:{name}") == (verified / name).read_text()
    assert git("show", f"HEAD:{docs.NAV}") == "Getting started\n"
    assert results["independent"]["status"] == "passed"
    if matching:
        assert "run " + program in results["revise"]["checks"]
        assert results["snippet"]["status"] == results["revise"]["status"] == "passed"
        assert block.format(updated) in git("show", f"HEAD:{path}")
        assert git("show", f"HEAD:{program}") == updated + "\n"
    else:
        assert results["snippet"]["status"] == "unavailable"
        assert results["revise"]["status"] == "invalid"
        assert results["revise"]["checks"] == ["probe", "render"]
        assert "supply a runnable program" in prs[0]["body"]
        assert "supply an exact unique source excerpt" in prs[0]["body"]
        assert before in git("show", f"HEAD:{path}")
        assert "helper" not in git("diff", TAG, "HEAD")


@pytest.mark.parametrize(
    ("program", "counterpart"),
    [
        ("print(1)", "print(1)"),
        ("print(1)", "# print(1)"),
        ("print(1)", 'message = "print(1)"'),
        ("def demo(): print(1)\ndemo()", "def demo(): print(1)"),
    ],
    ids=["both", "comment", "string", "no-longer-called"],
)
def test_independent_readme_listings(release, monkeypatch, program, counterpart):
    verified = Path.cwd()
    pin = "pip install neo4j-agent-memory==0.9.0"
    first = edit("first", "README.md", pin, pin + "\n```python\nprint(1)\n```")
    first["files"].append(
        {
            "path": "examples/demo.py",
            "before": "raise RuntimeError('old call')",
            "after": program,
        }
    )
    second = edit("second", "README.md", "old API", "```python\nprint(2)\n```")
    second["files"].append(
        {"path": "examples/second.py", "before": "print(0)", "after": "print(2)"}
    )
    instructions = edit("instructions", docs.NAV, "Start", "Run demo.py", depends_on=["first"])
    edits = [first, second, instructions]
    if counterpart != program:
        # Only the final page check can see that this earlier listing lost its evidence.
        edits.append(edit("reduce", "examples/demo.py", program, counterpart))
    prs, results = run(release, monkeypatch, edits)
    for path in ("README.md", "examples/demo.py", "examples/second.py", docs.NAV):
        assert git("show", f"HEAD:{path}") == (verified / path).read_text()
    body = prs[0]["body"]
    readme = Path("README.md").read_text()
    assert pin in readme and "print(2)" in readme
    assert results["second"]["status"] == "passed"
    assert "run examples/second.py" in body
    assert Path("examples/second.py").read_text() == "print(2)\n"
    if counterpart == program:
        assert results["first"]["status"] == results["instructions"]["status"] == "passed"
        assert "print(1)" in readme and "run examples/demo.py" in body
        assert Path("examples/demo.py").read_text() == "print(1)\n"
        assert "Run demo.py" in Path(docs.NAV).read_text()
    else:
        assert results["first"]["status"] == results["instructions"]["status"] == "unavailable"
        assert results["reduce"]["status"] == "invalid"
        assert "supply a runnable program" in body and "Explain instructions" in body
        assert "print(1)" not in readme and "Run demo.py" not in Path(docs.NAV).read_text()
        assert "old call" in Path("examples/demo.py").read_text()


@pytest.mark.parametrize(
    ("listing", "program", "diagnostic"),
    [
        ("~~~python\nraise ValueError()\n~~~", None, "supply a runnable program"),
        (
            "```python\nraise ValueError()\n```",
            "if False:\n    raise ValueError()",
            "supply a runnable program",
        ),
        ("```python\nprint(1)\n```", "def demo(): print(1)", "supply a runnable program"),
        ("```python\nprint(1)\n```", "import os\nprint(1)\nos._exit(0)", "No execution evidence"),
        ("  ~~~~ python  \n  print(1)\n  ~~~~", "def demo(): print(1)\ndemo()", None),
    ],
    ids=["no-program", "dead-branch", "uncalled", "missing-evidence", "called"],
)
def test_readme_execution_evidence(release, monkeypatch, listing, program, diagnostic):
    verified = Path.cwd()
    pin = "pip install neo4j-agent-memory==0.9.0"
    first = edit("first", "README.md", "old API", listing)
    if program:
        first["files"].append(
            {
                "path": "examples/demo.py",
                "before": "raise RuntimeError('old call')",
                "after": program,
            }
        )
    independent = edit("independent", "README.md", pin, pin + "\nReleased API")
    instructions = edit("instructions", docs.NAV, "Start", "Run demo.py", depends_on=["first"])
    prs, results = run(release, monkeypatch, [first, independent, instructions])
    for path in ("README.md", "examples/demo.py", docs.NAV):
        assert git("show", f"HEAD:{path}") == (verified / path).read_text()
    readme = git("show", "HEAD:README.md")
    assert pin + "\nReleased API" in readme
    assert results["independent"]["status"] == "passed"
    if diagnostic:
        assert results["first"]["status"] == results["instructions"]["status"] == "unavailable"
        assert diagnostic in prs[0]["body"] and "Explain instructions" in prs[0]["body"]
        assert listing not in readme and "old API" in readme
        assert git("diff", "--name-only", TAG).strip() == "README.md"
    else:
        assert results["first"]["status"] == results["instructions"]["status"] == "passed"
        assert listing in readme and "Run demo.py" in Path(docs.NAV).read_text()
        assert "run examples/demo.py" in prs[0]["body"]


@pytest.mark.parametrize(
    ("listing", "program", "rejected"),
    [
        (
            "[source,Python]\n----\nraise RuntimeError()\n----",
            "print('executed')",
            True,
        ),
        (
            "[source,python]\n-----\nraise RuntimeError()\n-----",
            "print('executed')",
            True,
        ),
        (
            "[source,Python]\n----\nprint('executed')\n----",
            "print('executed')",
            False,
        ),
    ],
    ids=["four-hyphen-mixed-case", "five-hyphen-lowercase", "executed-program"],
)
def test_asciidoc_listing_execution_evidence(release, monkeypatch, listing, program, rejected):
    verified = Path.cwd()
    first = edit("first", INDEX, "Guides", "Guides\n" + listing)
    first["files"].append(
        {
            "path": "examples/demo.py",
            "before": "raise RuntimeError('old call')",
            "after": program,
        }
    )
    instructions = edit("instructions", docs.NAV, "Start", "Run demo.py", depends_on=["first"])
    independent = edit("independent", "README.md", "old API", "Released API")
    prs, results = run(release, monkeypatch, [first, instructions, independent])
    assert results["independent"]["status"] == "passed"
    assert git("show", f"HEAD:{docs.NAV}") == (verified / docs.NAV).read_text()
    assert "Released API" in git("show", "HEAD:README.md")
    if rejected:
        assert results["first"]["status"] == results["instructions"]["status"] == "unavailable"
        assert "supply a runnable program" in prs[0]["body"]
        assert listing not in git("show", f"HEAD:{INDEX}")
        assert "Run demo.py" not in git("show", f"HEAD:{docs.NAV}")
        assert "old call" in git("show", "HEAD:examples/demo.py")
    else:
        assert results["first"]["status"] == results["instructions"]["status"] == "passed"
        assert listing in git("show", f"HEAD:{INDEX}")
        assert "Run demo.py" in git("show", f"HEAD:{docs.NAV}")


def test_no_model_keeps_pins(release, monkeypatch):
    prs, _ = run(release, monkeypatch, None)
    assert "Codex unavailable" in prs[0]["body"]
    assert git("log", "-1", "--format=%s").strip() == f"{TAG}: Version updates"


def test_unencodable_draft_keeps_only_verified_pins(release, monkeypatch):
    invalid = edit("invalid", "README.md", "old API", "released \ud800 API")
    prs, results = run(release, monkeypatch, [invalid])
    assert "invalid" not in results
    assert results["pins"]["status"] == "passed"
    assert "Codex unavailable" in prs[0]["body"]
    assert "old API" in git("show", "HEAD:README.md")
    assert "==0.9.0" in git("show", "HEAD:README.md")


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


def published_draft(release, service, monkeypatch, edits):
    """Start again from main with only the pushed commits, PR and retained artifact."""
    directory, prs = release
    runner = Path.cwd()
    run(release, monkeypatch, edits)
    (pr,) = prs
    pr.update(number=123, state="open", head={"sha": service.head}, html_url=URL)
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


def test_refresh_unedited_pending_pr(release, service, monkeypatch):
    pr = published_draft(release, service, monkeypatch, [])
    run(release, monkeypatch, [new_lesson()])
    assert service.writes == [("PATCH", pr["body"])]
    assert "New material" in pr["body"] and "## Pending" not in pr["body"]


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


@pytest.mark.parametrize("update", [False, True], ids=["create", "update"])
def test_resume_interrupted_pr(release, service, monkeypatch, update):
    interrupt(release, service, monkeypatch, update)
    retry(release, monkeypatch, resume=True)
    (pr,) = release[1]
    if not update:
        assert pr["head"] == docs.branch(TAG)
        pr.update(number=123, state="open", head={"sha": service.head}, html_url=URL)
    assert pr["draft"] and pr["head"]["sha"] == service.head
    first, body = pr["body"].split("\n", 1)
    assert first == docs.marker(service.head, body)
    assert "New material" in body and "## Pending" not in body
    retry(release, monkeypatch)
    assert service.pushes == [service.head]
    assert service.writes == [("PATCH" if update else "POST", pr["body"])] * 2
    assert len(release[1]) == 1


@pytest.mark.parametrize(
    "change", ["head", "body", "closed", "ready", "workflow", "release", "unknown"]
)
def test_preserve_changes_after_interruption(release, service, monkeypatch, change):
    interrupt(release, service, monkeypatch, change != "unknown")
    prs = release[1]
    if change == "head":
        service.head = prs[0]["head"]["sha"] = "b" * 40
    elif change == "body":
        prs[0]["body"] += "Reviewer notes"
    elif change == "closed":
        prs[0]["state"] = "closed"
    elif change == "ready":
        prs[0]["draft"] = False
    elif change == "workflow":
        service.workflow = "unrelated.yml"
    elif change == "release":
        path = release[0] / "intent.json"
        intent = json.loads(path.read_text())
        intent["release"]["run_id"] = "999"
        with zipfile.ZipFile(path.parent.parent / "intent.zip", "w") as archive:
            archive.writestr(path.name, json.dumps(intent))
    else:
        service.head = "c" * 40
    retry(release, monkeypatch)
    assert len(service.writes) == len(service.pushes) == 1


def test_preserve_edit_between_recovery_and_write(release, service, monkeypatch):
    interrupt(release, service, monkeypatch, True)
    directory, prs = release
    fresh_directory(directory)
    docs.prepare(directory)
    assert (directory / "intent.json").exists()
    prs[0]["body"] += "Reviewer notes"
    monkeypatch.setattr(sys, "argv", ["docs_followup", "resume"])
    docs.main()
    assert len(service.writes) == len(service.pushes) == 1


def setup_fix(key):
    return edit(key, "README.md", "old API", "Run setup before the released API")


@pytest.mark.parametrize(
    "proposals",
    [
        None,
        [edit("repair", "README.md", "old API", "Unrelated prose")],
        [setup_fix("same")],
        [edit("conflict", "README.md", "released API", "wrong API")],
    ],
    ids=["missing", "replaced", "unchanged", "conflict"],
)
def test_preserve_more_verified_work(release, service, monkeypatch, proposals):
    pr = published_draft(release, service, monkeypatch, [setup_fix("repair")])
    before = docs.snapshot(pr)
    _, results = run(release, monkeypatch, proposals)
    if "repair" in results:
        assert results["repair"]["status"] == "invalid"
    assert docs.snapshot(pr) == before and service.head == before["head"]
    assert not service.pushes and not service.writes
    assert not (release[0] / "intent.json").exists()
    assert "drop verified changes" in (release[0].parent / "summary").read_text()


@pytest.mark.parametrize(
    "change",
    ["moved", "failed", "addition"],
)
def test_refresh_deleted_line(release, service, monkeypatch, change):
    pr = published_draft(
        release, service, monkeypatch, [edit("remove", GUIDE, "Obsolete advice\n", "")]
    )
    verified = Path.cwd()
    before = docs.snapshot(pr)
    original = "= Heading\nRetained text\n"
    assert git("show", f"{service.head}:{GUIDE}") == original
    if change == "moved":
        proposals = [
            edit("tidy", GUIDE, "Obsolete advice\n", ""),
            edit("heading", GUIDE, "= Heading", "= New heading"),
            edit("append", GUIDE, "Retained text", "Retained text\nObsolete advice"),
        ]
    elif change == "failed":
        proposals = [edit("broken", "examples/second.py", "print(0)", "raise ValueError()")]
    else:
        proposals = [edit("append", GUIDE, "Retained text", "Retained text\nExtra advice")]
    _, results = run(release, monkeypatch, proposals)
    if change == "addition":
        assert service.pushes == [service.head] and service.head != before["head"]
        assert service.writes == [("PATCH", pr["body"])]
        assert git("show", f"{service.head}:{GUIDE}") == original + "Extra advice\n"
        assert (verified / GUIDE).read_bytes() == Path(GUIDE).read_bytes()
    else:
        if change == "failed":
            assert results["broken"]["status"] == "failed"
        else:
            assert (
                verified / GUIDE
            ).read_text() == "= New heading\nRetained text\nObsolete advice\n"
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert git("-C", str(verified), "show", f"{service.head}:{GUIDE}") == original
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()


@pytest.mark.parametrize(
    ("path", "before_steps", "proposed", "preserve"),
    [
        (GUIDE, "Obsolete advice", "Call API\nRun setup\nNew note", True),
        (GUIDE, "Obsolete advice", "Run setup\nNew note\nCall API", False),
        (STEPS, "Call API\nRun setup", "Call API\nNew note", True),
        (STEPS, "Call API\nRun setup", "Run setup\nCall API\n\nNew note", False),
    ],
    ids=["reversed", "addition", "removed-step", "repeated-separator"],
)
def test_refresh_verified_order(
    release, service, monkeypatch, path, before_steps, proposed, preserve
):
    steps = "Run setup\nCall API"
    pr = published_draft(release, service, monkeypatch, [edit("steps", path, before_steps, steps)])
    before = docs.snapshot(pr)
    runner = Path.cwd()
    original = git("show", f"{service.head}:{path}")
    assert original == git("show", f"{TAG}:{path}").replace(before_steps, steps)
    run(release, monkeypatch, [edit("note", path, steps, proposed)])
    expected = original.replace(steps, proposed)
    assert (runner / path).read_text() == expected
    if preserve:
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert git("-C", str(runner), "show", f"{service.head}:{path}") == original
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()
        assert "drop verified changes" in (release[0].parent / "summary").read_text()
    else:
        assert service.pushes == [service.head] and service.head != before["head"]
        assert service.writes == [("PATCH", pr["body"])]
        assert git("show", f"{service.head}:{path}") == expected


def test_refresh_rechecks_inherited_program(release, service, monkeypatch):
    program = "examples/second.py"
    example = edit(
        "repair",
        program,
        "print(0)",
        "from pathlib import Path\nassert 'unsafe' not in Path(__file__).parents[1].joinpath('README.md').read_text()",
    )
    pr = published_draft(release, service, monkeypatch, [example])
    before = docs.snapshot(pr)
    verified = Path.cwd()
    _, results = run(release, monkeypatch, [edit("update", "README.md", "old API", "unsafe")])
    assert any(
        row["status"] == "failed" and "run " + program in row["checks"] for row in results.values()
    )
    assert docs.snapshot(pr) == before and service.head == before["head"]
    assert "old API" in git("-C", str(verified), "show", f"{service.head}:README.md")
    assert not service.pushes and not service.writes
    assert not (release[0] / "intent.json").exists()


@pytest.mark.parametrize("mismatch", [False, True], ids=["extra-file", "mismatch"])
def test_refresh_replays_only_verified_inputs(release, service, monkeypatch, mismatch):
    pr = published_draft(release, service, monkeypatch, [setup_fix("repair")])
    before = docs.snapshot(pr)
    verify = docs.verify

    def altered_checks(directory, context, edits):
        verify(directory, context, edits)
        path = directory / "results.json"
        results = json.loads(path.read_text())
        results["more"]["files"] = {"unexpected.md": "extraneous"}
        results["more"]["digests"]["unexpected.md"] = "untrusted"
        if mismatch:
            results["more"]["digests"][GUIDE] = "wrong"
        path.write_text(json.dumps(results))

    monkeypatch.setattr(docs, "verify", altered_checks)
    run(release, monkeypatch, [edit("more", GUIDE, "Retained text", "Extra material")])
    assert not Path("unexpected.md").exists()
    if mismatch:
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()
    else:
        assert service.pushes == [service.head]
        assert service.writes == [("PATCH", pr["body"])]
        assert "Extra material" in git("show", f"HEAD:{GUIDE}")
        assert "Run setup" in git("show", "HEAD:README.md")


def test_preserve_main_drift(release, service, monkeypatch):
    pr = published_draft(release, service, monkeypatch, [setup_fix("repair")])
    before = docs.snapshot(pr)
    commit("main moved", {"README.md": "Changed on main\n"})
    docs.prepare(release[0])
    assert docs.snapshot(pr) == before and service.head == before["head"]
    assert not service.pushes and not service.writes
    assert not (release[0] / "context.json").exists()
    assert not (release[0] / "intent.json").exists()


def test_refresh_prior_lesson(release, service, monkeypatch):
    unavailable = edit("later", GUIDE, "Retained text", "New text", requires=["MISSING_SERVICE"])
    pr = published_draft(release, service, monkeypatch, [new_lesson(), unavailable])
    runner = Path.cwd()
    _, results = run(
        release,
        monkeypatch,
        [
            edit(
                "extend", PAGE, "Expected output is 0.9.0", "Expected output is 0.9.0\nSee README."
            ),
            setup_fix("setup"),
        ],
    )
    assert service.pushes == [service.head]
    assert service.writes == [("PATCH", pr["body"])]
    assert (runner / SAMPLE).with_suffix(".ran").read_text() == "0.9.0"
    assert any("run " + SAMPLE in row["checks"] for row in results.values())
    assert git("log", "--reverse", "--format=%s", f"{TAG}..HEAD").splitlines() == [
        f"{TAG}: {title}" for title in docs.GROUPS.values()
    ]
    assert "Run setup" in git("show", "HEAD~1:README.md")
    assert not git("ls-tree", "HEAD~1", "--", PAGE)
    assert "See README." in git("show", f"HEAD:{PAGE}") == (runner / PAGE).read_text()


def test_refresh_renamed_fix_with_more_material(release, service, monkeypatch):
    pr = published_draft(release, service, monkeypatch, [setup_fix("repair")])
    run(
        release,
        monkeypatch,
        [
            setup_fix("setup"),
            edit("more", "README.md", "released API", "released API\nSee the new lesson."),
            new_lesson(),
        ],
    )
    assert service.pushes == [pr["head"]["sha"]]
    assert service.writes == [("PATCH", pr["body"])]
    assert "`setup`" in pr["body"] and "`repair`" not in pr["body"]
    assert "Run setup before the released API\nSee the new lesson." in git("show", "HEAD:README.md")
    assert Path(PAGE).exists()


@pytest.mark.parametrize(
    "change", ["missing", "expired", "duplicate", "head", "release", "base", "title"]
)
def test_preserve_unverifiable_draft(release, service, monkeypatch, change):
    directory, _ = release
    pr = published_draft(release, service, monkeypatch, [setup_fix("repair")])
    archive = directory.parent / "intent.zip"
    if change == "missing":
        archive.unlink()
    elif change == "expired":
        service.expired = True
    elif change == "duplicate":
        service.duplicates = 2
    elif change == "title":
        pr["title"] = "Reviewer title"
    else:
        with zipfile.ZipFile(archive) as prior:
            intent = json.loads(prior.read("intent.json"))
        intent[change] = "a" * 40
        with zipfile.ZipFile(archive, "w") as revised:
            revised.writestr("intent.json", json.dumps(intent))
    docs.prepare(directory)
    assert "Cannot verify publisher intent" in (directory.parent / "summary").read_text()
    assert not (directory / "context.json").exists() and not (directory / "intent.json").exists()
    assert not service.pushes and not service.writes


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
    for job in ("draft", "verify"):
        assert "needs.prepare.outputs.resume != 'true'" in jobs[job]["if"]
    steps = jobs["write"]["steps"]
    archive = next(s for s in steps if "docs-intent-" in str(s))
    assert archive["with"]["if-no-files-found"] == "error"
    assert steps.index(archive) < next(
        i for i, s in enumerate(steps) if "docs_followup write" in str(s)
    )
    assert "docs_followup resume" in str(steps)
