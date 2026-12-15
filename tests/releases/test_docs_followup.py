"""Verify first-run docs drafting and listing checks with simulated services."""

from pathlib import Path

import pytest
import yaml

from scripts.python_release import docs_followup as docs
from scripts.python_release.evidence import git
from tests.releases.docs_support import FEATURE, INDEX, PAGE, SAMPLE, TAG, new_lesson, run
from tests.releases.docs_support import package as package
from tests.releases.docs_support import release as release
from tests.releases.docs_support import service as service
from tests.releases.test_consumers import URL, edit, write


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
