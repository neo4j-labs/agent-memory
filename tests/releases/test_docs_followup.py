"""Verify first-run docs drafting and listing checks with simulated services."""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from scripts.python_release import docs_followup as docs
from scripts.python_release import github_api
from scripts.python_release.evidence import git
from tests.releases.docs_support import FEATURE, INDEX, PAGE, SAMPLE, TAG, new_lesson, run
from tests.releases.docs_support import package as package
from tests.releases.docs_support import release as release
from tests.releases.docs_support import service as service
from tests.releases.test_consumers import URL, edit, write


def test_import_without_tests():
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""
                import sys

                class BlockTests:
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname == "tests" or fullname.startswith("tests."):
                            raise ImportError(f"Unexpected test import: {fullname}")

                sys.meta_path.insert(0, BlockTests())
                from scripts import docs_listings
                from scripts.python_release import docs_followup, verification

                assert verification.code_blocks is docs_listings.code_blocks
                assert verification.expand_example_includes is docs_listings.expand_example_includes
                assert verification.ExampleIncludes is docs_listings.ExampleIncludes
                sys.meta_path.pop(0)

                from tests.docs.utils import extract_code

                assert extract_code.code_blocks is docs_listings.code_blocks
                assert extract_code.expand_example_includes is docs_listings.expand_example_includes
                """),
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def test_created_draft_response(release, service):
    service.head = "a" * 40
    payload = {
        "head": docs.branch(TAG),
        "base": "main",
        "draft": True,
        "title": "Docs for the release",
        "body": "Pending review",
    }
    created = github_api.request("pulls", payload)
    assert docs.current_pr(TAG) == created
    assert created == {
        "number": 123,
        "html_url": URL,
        "state": "open",
        "draft": True,
        "title": payload["title"],
        "body": payload["body"],
        "head": {"sha": service.head},
    }


def test_release_pr_runs_only_verified_edits(release, service, monkeypatch):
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
    (post,) = service.posts
    assert post["base"] == "main" and post["draft"] and post["head"] == f"docs/{TAG}"
    assert docs.current_pr(TAG) == pr
    assert pr["head"]["sha"] == git("rev-parse", "HEAD").strip()
    assert pr["title"] == post["title"] and pr["body"] == post["body"]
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


def included_example(selector, *, call=True, registered=False):
    target = "recipes/demo.py" if registered else "version.py"
    path = "examples/demo.py" if registered else SAMPLE
    source = """# tag::ready[]
print('ready')
# end::ready[]
print('gap')
# tag::show[]
def show():
    print('old')
# end::show[]
"""
    # An identical statement outside the selected region cannot verify the listing.
    if not call:
        source += "def show():\n    print('new')\n"
    source += "show()\n"
    block = f"[source,python]\n----\ninclude::example${target}[{selector}]\n----\n"
    files = {PAGE: "= Heading\n" + block * 2, path: source}
    if registered:
        files["docs/extensions/example-files.json"] = json.dumps({target: path})
    return files


@pytest.mark.parametrize(
    ("release", "path", "before", "after", "reason"),
    [
        (
            included_example("tags=ready;show"),
            SAMPLE,
            "print('old')",
            "print('new')",
            None,
        ),
        (
            included_example("tag=show", call=False),
            SAMPLE,
            "print('old')",
            "print('new')",
            "execution evidence",
        ),
        (
            included_example("tag=show", call=False, registered=True),
            "examples/demo.py",
            "print('old')",
            "print('new')",
            "execution evidence",
        ),
        (
            included_example("tag=show", call=False),
            SAMPLE,
            "print('gap')",
            "print('outside')\nprint('gap')",
            None,
        ),
        (
            included_example("tag=show"),
            SAMPLE,
            "# tag::show[]",
            "# tag::gone[]",
            "Missing example tags",
        ),
        (
            included_example("tag=show"),
            SAMPLE,
            "# end::show[]",
            "# end::gone[]",
            "Unclosed example tags",
        ),
        (
            included_example("", call=False),
            SAMPLE,
            "print('old')",
            "print('new')",
            None,
        ),
    ],
    ids=["executed", "uncalled", "registered", "outside", "missing", "unclosed", "whole"],
    indirect=["release"],
)
def test_included_source_edit(release, monkeypatch, path, before, after, reason):
    verified = Path.cwd()
    original = Path(path).read_bytes()
    page = Path(PAGE).read_bytes()
    prs, results = run(
        release,
        monkeypatch,
        [
            edit("source", path, before, after),
            edit("usage", docs.NAV, "Start", "Run it", depends_on=["source"]),
            edit("independent", INDEX, "Guides", "Guides and examples"),
        ],
    )
    assert results["independent"]["status"] == "passed"
    assert "run " + path in results["source"]["checks"]
    assert (verified / PAGE).read_bytes() == Path(PAGE).read_bytes() == page
    assert git("show", f"HEAD:{PAGE}").encode() == page
    expected = original if reason else original.replace(before.encode(), after.encode())
    assert Path(path).read_bytes() == (verified / path).read_bytes() == expected
    assert git("show", f"HEAD:{path}").encode() == expected
    assert git("show", f"HEAD:{INDEX}") == "Guides and examples\n"
    if reason:
        assert results["source"]["status"] == results["usage"]["status"] == "unavailable"
        assert PAGE in results["source"]["checks"] and "docs" not in results["source"]["checks"]
        assert f"{PAGE}:2:" in results["source"]["reason"]
        assert reason in results["source"]["reason"] and reason in prs[0]["body"]
        assert "Explain usage" in prs[0]["body"] and "show" in prs[0]["body"]
        assert git("show", f"HEAD:{docs.NAV}") == "Start\n"
    else:
        assert results["source"]["status"] == results["usage"]["status"] == "passed"
        assert git("show", f"HEAD:{docs.NAV}") == "Run it\n"


@pytest.mark.parametrize(
    "release", [included_example("tag=show")], indirect=True, ids=["selective-rollback"]
)
def test_included_source_loses_evidence(release, monkeypatch):
    verified = Path.cwd()
    original = Path(SAMPLE).read_text()
    page = Path(PAGE).read_text()
    prs, results = run(
        release,
        monkeypatch,
        [
            edit("source", SAMPLE, "print('old')", "print('new')"),
            edit("usage", docs.NAV, "Start", "Run it", depends_on=["source"]),
            edit("heading", PAGE, "Heading", "Instructions"),
            edit("caller", SAMPLE, "\nshow()\n", "\nprint('new')\n"),
        ],
    )
    assert results["source"]["status"] == results["usage"]["status"] == "unavailable"
    assert results["heading"]["status"] == results["caller"]["status"] == "passed"
    assert "docs" in results["source"]["checks"]  # Passed staging before the caller changed.
    assert "execution evidence" in results["source"]["reason"]
    assert "Explain usage" in prs[0]["body"] and "execution evidence" in prs[0]["body"]
    for path, expected in {
        SAMPLE: original.replace("\nshow()\n", "\nprint('new')\n"),
        PAGE: page.replace("Heading", "Instructions"),
        docs.NAV: "Start\n",
    }.items():
        assert git("show", f"HEAD:{path}") == (verified / path).read_text() == expected


LISTING_PROGRAM = """# tag::future[]
from __future__ import annotations
# end::future[]
# tag::first[]
print(1)
# end::first[]
print(2)
# tag::last[]
print(3)
# end::last[]
# tag::unused[]
def optional():
    print(4)
# end::unused[]
if True:
    # tag::indented[]
    value = 4
    # end::indented[]
"""
FIRST = "include::example$version.py[tag=first]"
LAST = "include::example$version.py[tag=last]"


@pytest.mark.parametrize("release", [{SAMPLE: "print(0)\n"}], indirect=True)
@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (f"{FIRST}\n{LAST}", None),
        (f"{FIRST}\n\n{LAST}", None),
        (f"include::example$version.py[tag=indented]\n{LAST}", "unexpected indent"),
        (f"{FIRST}\ninclude::example$version.py[tag=future]", "from __future__ imports"),
        (f"{FIRST}\n\ninclude::example$version.py[tag=unused]", "execution evidence"),
        ("include::example$version.py[]", None),
        (f"{FIRST}\nprint(2)", None),
        (f"{FIRST}\nprint(3)", "supply a runnable program"),
        # The rendered listing is the entire source, including the uncalled function.
        (LISTING_PROGRAM.replace("print(1)", FIRST), "supply a runnable program"),
    ],
    ids=[
        "adjacent",
        "blank",
        "indented",
        "late-future",
        "unused",
        "whole",
        "mixed",
        "mixed-gap",
        "mixed-identical",
    ],
)
def test_listing_provenance(release, monkeypatch, code, reason):
    listing = f"[source,python]\n----\n{code}\n----"
    change = edit("listing", INDEX, "Guides", listing)
    change["files"].append({"path": SAMPLE, "before": "print(0)\n", "after": LISTING_PROGRAM})
    clarify = edit("clarify", "README.md", "old API", "released API")
    _, results = run(release, monkeypatch, [clarify, change])
    assert results["clarify"]["status"] == "passed"
    assert "released API" in git("show", "HEAD:README.md")
    if reason:
        assert results["listing"]["status"] == "unavailable"
        assert f"{INDEX}:1:" in results["listing"]["reason"]
        assert reason in results["listing"]["reason"]
        assert git("show", f"HEAD:{INDEX}") == "Guides\n"
    else:
        assert results["listing"]["status"] == "passed"
        assert git("show", f"HEAD:{INDEX}") == listing + "\n"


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


def test_large_docs_prompt_uses_tag_without_trimming_verification(release, monkeypatch):
    directory, _ = release
    real_git = docs.git
    urls = [URL + str(n) for n in range(7000)]

    def large_record(*args):
        value = real_git(*args)
        if args[0] == "show" and args[1].endswith(docs.candidate.RECORD):
            return json.dumps(dict(json.loads(value), changes=[{"url": url} for url in urls]))
        return value

    monkeypatch.setattr(docs, "git", large_record)
    docs.prepare(directory)
    evidence = json.loads((directory / "context.json").read_text())["evidence"]
    assert evidence["changes"] == urls and evidence["features"][0]["text"] == FEATURE
    prompt = (directory / "prompt.txt").read_text()
    assert len(prompt) <= docs.prompt_batches.MAX_PROMPT
    assert docs.candidate.RECORD in prompt and TAG in prompt


def test_no_model_keeps_pins(release, monkeypatch):
    prs, _ = run(release, monkeypatch, None)
    assert "Codex unavailable" in prs[0]["body"]
    assert "[!WARNING]" in prs[0]["body"]
    assert "[!WARNING]" in (release[0].parent / "summary").read_text()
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
