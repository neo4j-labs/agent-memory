"""Rehearse recovery and refresh of existing docs drafts with simulated services."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.python_release import docs_followup as docs
from scripts.python_release.docs_plan import EditPlan
from scripts.python_release.docs_projection import net_changes, project, retains_changes
from scripts.python_release.evidence import git
from tests.releases.docs_support import (
    GUIDE,
    PAGE,
    SAMPLE,
    STEPS,
    TAG,
    fresh_directory,
    interrupt,
    new_lesson,
    pending,
    published_draft,
    retry,
    run,
)
from tests.releases.docs_support import package as package
from tests.releases.docs_support import release as release
from tests.releases.docs_support import service as service
from tests.releases.test_candidate import commit
from tests.releases.test_consumers import URL, edit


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


def test_refresh_unedited_pending_pr(release, service, monkeypatch):
    pr = published_draft(release, service, monkeypatch, [])
    run(release, monkeypatch, [new_lesson()])
    assert docs.current_pr(TAG) == pr
    assert service.pushes == [pr["head"]["sha"]]
    assert service.writes == [("PATCH", pr["body"])]
    assert "New material" in pr["body"] and "## Pending" not in pr["body"]


def description_body(size):
    # The marker has a fixed-width commit SHA and body digest.
    prefix = docs.marker("a" * 40, "") + "\n"
    return "## Pending\n".ljust(size - len(prefix), "界")


def set_report_body(monkeypatch, body):
    compose = docs.compose

    def sized_report(*args):
        _, plan = compose(*args)
        return body, plan

    monkeypatch.setattr(docs, "compose", sized_report)


@pytest.mark.parametrize("refresh", [False, True], ids=["fresh", "refresh"])
@pytest.mark.parametrize("size", [65536, 65537])
def test_plan_description(release, service, monkeypatch, refresh, size):
    directory, _ = release
    if refresh:
        published_draft(release, service, monkeypatch, [])
    before = docs.snapshot(docs.current_pr(TAG))
    head = service.head
    output = directory.parent / "out"
    output.write_text("")
    body = description_body(size)
    set_report_body(monkeypatch, body)
    run(release, monkeypatch, [new_lesson()])
    intent = directory / "intent.json"
    if size > 65536:
        assert not intent.exists()
        assert "head=" not in output.read_text()
        assert not service.pushes and not service.writes
        assert service.head == head and docs.snapshot(docs.current_pr(TAG)) == before
        summary = (directory.parent / "summary").read_text()
        assert "65536" in summary and "shorten" in summary.lower()
        return

    assert json.loads(intent.read_text())["body"] == body
    description = docs.marker(service.head, body) + "\n" + body
    assert len(description) == size and len(description.encode()) > 131072
    assert docs.current_pr(TAG)["body"] == description
    assert service.pushes == [service.head]
    assert service.writes == [("PATCH" if refresh else "POST", description)]


def test_resume_interrupted_description(release, service, monkeypatch):
    body = description_body(65536)
    set_report_body(monkeypatch, body)
    interrupt(release, service, monkeypatch, True)
    description = docs.marker(service.head, body) + "\n" + body
    assert len(description) == 65536 and len(description.encode()) > 131072
    retry(release, monkeypatch, resume=True)
    assert docs.current_pr(TAG)["body"] == description
    assert service.pushes == [service.head]
    assert service.writes == [("PATCH", description)] * 2


@pytest.mark.parametrize("resume", [False, True], ids=["write", "resume"])
def test_oversized_description_before_write(release, service, resume):
    head = git("rev-parse", "HEAD").strip()
    if resume:
        service.head = head
    intent = {
        "head": head,
        "release": {"tag": TAG},
        "previous": None,
        "body": description_body(65537),
    }
    docs.write_pr(intent, resume=resume)
    assert not service.pushes and not service.writes
    assert "65536" in (release[0].parent / "summary").read_text()


def test_oversized_description_in_saved_intent(release, service, monkeypatch):
    interrupt(release, service, monkeypatch, True)
    directory, (pr,) = release
    before = docs.snapshot(pr)
    service.pushes.clear()
    service.writes.clear()
    intent = json.loads((directory / "intent.json").read_text())
    intent["body"] = description_body(65537)
    with zipfile.ZipFile(directory.parent / "intent.zip", "w") as archive:
        archive.writestr("intent.json", json.dumps(intent))
    retry(release, monkeypatch)
    assert "resume=true" not in (directory.parent / "out").read_text()
    assert "65536" in (directory.parent / "summary").read_text()
    assert not service.pushes and not service.writes
    assert service.head == before["head"] and docs.snapshot(pr) == before


@pytest.mark.parametrize("update", [False, True], ids=["create", "update"])
def test_resume_stops_after_new_release(release, service, monkeypatch, update):
    interrupt(release, service, monkeypatch, update)
    directory, _ = release
    head = service.head
    before = docs.snapshot(docs.current_pr(TAG))
    output = directory.parent / "out"
    output.write_text("")
    commit("next release", {docs.candidate.RECORD: json.dumps({"version": "0.10.0"})})
    with pytest.raises(ValueError, match="main has moved to a different release"):
        retry(release, monkeypatch, resume=True)
    assert not (directory / "intent.json").exists()
    assert not output.read_text()
    assert service.head == head and docs.snapshot(docs.current_pr(TAG)) == before
    assert len(service.pushes) == len(service.writes) == 1


@pytest.mark.parametrize("update", [False, True], ids=["create", "update"])
def test_resume_interrupted_pr(release, service, monkeypatch, update):
    interrupt(release, service, monkeypatch, update)
    retry(release, monkeypatch, resume=True)
    (pr,) = release[1]
    assert docs.current_pr(TAG) == pr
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
    assert docs.current_pr(TAG)["body"].endswith("Reviewer notes")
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
    ("intermediate", "restore"),
    [(False, False), (True, False), (True, True)],
    ids=["direct", "via-interim", "restore-baseline"],
)
def test_refresh_net_changes(release, service, monkeypatch, intermediate, restore):
    old, interim, final = "Obsolete advice", "Interim advice", "Final advice"
    edits = [edit("temporary", GUIDE, old, interim)] if intermediate else []
    edits.append(edit("final", GUIDE, interim if intermediate else old, final))
    pr = published_draft(release, service, monkeypatch, edits)
    before = docs.snapshot(pr)
    runner = Path.cwd()
    original = "= Heading\nFinal advice\nRetained text\n"
    assert git("show", f"{service.head}:{GUIDE}") == original

    extra = old if restore else interim
    _, results = run(
        release, monkeypatch, [edit("append", GUIDE, "Retained text", "Retained text\n" + extra)]
    )
    assert all(row["status"] == "passed" for row in results.values())
    expected = original + extra + "\n"
    assert (runner / GUIDE).read_text() == expected
    if restore:
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert git("-C", str(runner), "show", f"{service.head}:{GUIDE}") == original
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()
        assert "drop verified changes" in (release[0].parent / "summary").read_text()
        return

    assert service.pushes == [service.head] and service.head != before["head"]
    assert service.writes == [("PATCH", pr["body"])]
    assert git("show", f"{service.head}:{GUIDE}") == expected
    sha = git("rev-parse", "--short", service.head).strip()
    section = pr["body"].split(f"## Existing content ({sha})\n\n")[1].split("\n\n")[0]
    assert "Explain temporary" not in pr["body"]
    assert "Explain final" in section and "Explain append" in section
    assert section.count(f"[source]({URL}) · Passed `docs, pins, probe, pytest") == 2


def test_refresh_between_adjacent_changes(release, service, monkeypatch):
    pr = published_draft(
        release,
        service,
        monkeypatch,
        [
            edit("first", GUIDE, "Obsolete", "Updated"),
            edit("second", GUIDE, "Retained", "Important"),
        ],
    )
    _, results = run(release, monkeypatch, [edit("more", GUIDE, "advice", "tips")])
    assert all(row["status"] == "passed" for row in results.values())
    assert service.pushes == [service.head] and service.writes == [("PATCH", pr["body"])]
    assert git("show", f"{service.head}:{GUIDE}") == "= Heading\nUpdated tips\nImportant text\n"
    assert all(f"Explain {key}" in pr["body"] for key in ("first", "second", "more"))


def test_refresh_duplicate_in_prior_draft(release, service, monkeypatch):
    # Only the first of the adjacent copies came from the verified edit.
    pr = published_draft(
        release, service, monkeypatch, [edit("repeat", GUIDE, "Obsolete advice", "Retained text")]
    )
    before = docs.snapshot(pr)
    _, results = run(
        release,
        monkeypatch,
        [edit("replace", GUIDE, "= Heading\nRetained text", "= Heading\nNote")],
    )
    assert results["replace"]["status"] == "passed"
    assert docs.snapshot(pr) == before and service.head == before["head"]
    assert not service.pushes and not service.writes
    assert not (release[0] / "intent.json").exists()
    assert "drop verified changes" in (release[0].parent / "summary").read_text()


def test_refresh_cancelled_edit(release, service, monkeypatch):
    pr = published_draft(
        release,
        service,
        monkeypatch,
        [
            edit("heading", GUIDE, "= Heading", "= Setup"),
            edit("temporary", GUIDE, "Obsolete advice", "Interim advice"),
            edit("cancel", GUIDE, "Interim advice", "Obsolete advice"),
            edit("footer", GUIDE, "Retained text", "See examples"),
        ],
    )
    _, results = run(release, monkeypatch, [edit("update", GUIDE, "Obsolete advice", "New advice")])
    assert all(row["status"] == "passed" for row in results.values())
    assert service.pushes == [service.head] and service.writes == [("PATCH", pr["body"])]
    assert git("show", f"{service.head}:{GUIDE}") == "= Setup\nNew advice\nSee examples\n"
    assert "Explain temporary" not in pr["body"] and "Explain cancel" not in pr["body"]
    assert all(f"Explain {key}" in pr["body"] for key in ("heading", "footer", "update"))


@pytest.mark.parametrize(
    "change",
    ["moved", "reassembled", "failed", "addition", "repeated-line", "with-context"],
)
def test_refresh_deleted_line(release, service, monkeypatch, change):
    context = "Retained text\n" if change == "with-context" else ""
    remove = edit("remove", GUIDE, "Obsolete advice\n" + context, context)
    pr = published_draft(release, service, monkeypatch, [remove])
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
    elif change == "reassembled":
        proposals = [
            edit("append", GUIDE, "Retained text", "Retained text\nObsolete note"),
            edit("restore", GUIDE, "note", "advice"),
        ]
    elif change == "failed":
        proposals = [edit("broken", "examples/second.py", "print(0)", "raise ValueError()")]
    else:
        extra = "Extra advice" if change == "addition" else "Retained text"
        proposals = [edit("append", GUIDE, "Retained text", "Retained text\n" + extra)]
    _, results = run(release, monkeypatch, proposals)
    if change in ("addition", "repeated-line", "with-context"):
        assert service.pushes == [service.head] and service.head != before["head"]
        assert service.writes == [("PATCH", pr["body"])]
        assert git("show", f"{service.head}:{GUIDE}") == original + extra + "\n"
        assert (verified / GUIDE).read_bytes() == Path(GUIDE).read_bytes()
    else:
        if change == "failed":
            assert results["broken"]["status"] == "failed"
        else:
            heading = "= Heading" if change == "reassembled" else "= New heading"
            assert (verified / GUIDE).read_text() == f"{heading}\nRetained text\nObsolete advice\n"
            assert "drop verified changes" in (release[0].parent / "summary").read_text()
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert git("-C", str(verified), "show", f"{service.head}:{GUIDE}") == original
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()


@pytest.mark.parametrize(
    ("path", "before_steps", "excerpt", "proposed", "preserve"),
    [
        (GUIDE, "Obsolete advice", "Run setup\nCall API", "Call API\nRun setup\nNew note", True),
        (GUIDE, "Obsolete advice", "Run setup\nCall API", "Run setup\nNew note\nCall API", False),
        (STEPS, "Call API\nRun setup", "Run setup\nCall API", "Call API\nNew note", True),
        (
            STEPS,
            "Call API\nRun setup",
            "Run setup\nCall API",
            "Run setup\nCall API\n\nNew note",
            False,
        ),
        (GUIDE, "Obsolete advice", "Run", "Run\nSkip", True),
        (GUIDE, "Obsolete advice", "setup", "first\nsetup", True),
        (GUIDE, "Obsolete advice", "setup\nCall", "setup\nNew note\nCall", False),
        (GUIDE, "Obsolete", "advice", "tips", False),
    ],
    ids=[
        "reversed",
        "addition",
        "removed-step",
        "repeated-separator",
        "split-prefix",
        "split-suffix",
        "between-partial-lines",
        "outside-on-same-line",
    ],
)
def test_refresh_verified_order(
    release, service, monkeypatch, path, before_steps, excerpt, proposed, preserve
):
    steps = "Run setup\nCall API"
    pr = published_draft(release, service, monkeypatch, [edit("steps", path, before_steps, steps)])
    before = docs.snapshot(pr)
    runner = Path.cwd()
    original = git("show", f"{service.head}:{path}")
    assert original == git("show", f"{TAG}:{path}").replace(before_steps, steps)
    _, results = run(release, monkeypatch, [edit("note", path, excerpt, proposed)])
    assert results["note"]["status"] == "passed"
    expected = original.replace(excerpt, proposed)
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


@pytest.mark.parametrize(
    ("replacement", "preserve"),
    [
        ("Call API\nNew note", True),
        ("Call API\nRun setup\nNew note", True),
        ("Run setup\nCall API\nRun setup", True),
        ("Run setup\nNew note\nCall API", False),
    ],
    ids=["removed", "reversed", "ambiguous", "addition"],
)
def test_refresh_repeated_step(release, service, monkeypatch, replacement, preserve):
    steps = "Run setup\nCall API"
    pr = published_draft(
        release, service, monkeypatch, [edit("order", STEPS, "Call API\nRun setup", steps)]
    )
    before = docs.snapshot(pr)
    verified = Path.cwd()
    # The new heading moves the protected occurrence and repeats one of its steps.
    _, results = run(
        release,
        monkeypatch,
        [
            edit("heading", STEPS, "= Steps", "= New steps\nRun setup"),
            edit("change", STEPS, steps, replacement),
        ],
    )
    assert results["heading"]["status"] == results["change"]["status"] == "passed"
    expected = f"= New steps\nRun setup\n\n{replacement}\n"
    assert (verified / STEPS).read_text() == expected
    if preserve:
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert not service.pushes and not service.writes
        assert not (release[0] / "intent.json").exists()
        assert "drop verified changes" in (release[0].parent / "summary").read_text()
    else:
        assert service.pushes == [service.head] and service.head != before["head"]
        assert service.writes == [("PATCH", pr["body"])]
        assert git("show", f"{service.head}:{STEPS}") == expected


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


@pytest.mark.parametrize("repair", [False, True], ids=["extension", "with-repair"])
def test_refresh_prior_lesson(release, service, monkeypatch, repair):
    unavailable = edit("later", GUIDE, "Retained text", "New text", requires=["MISSING_SERVICE"])
    pr = published_draft(release, service, monkeypatch, [new_lesson(), unavailable])
    runner = Path.cwd()
    extension = edit(
        "extend", PAGE, "Expected output is 0.9.0", "Expected output is 0.9.0\nSee README."
    )
    edits = [extension, setup_fix("setup")] if repair else [extension]
    _, results = run(release, monkeypatch, edits)
    assert service.pushes == [service.head]
    assert service.writes == [("PATCH", pr["body"])]
    assert (runner / SAMPLE).with_suffix(".ran").read_text() == "0.9.0"
    assert not Path(SAMPLE).with_suffix(".ran").exists()
    (lesson,) = [key for key, row in results.items() if "run " + SAMPLE in row["checks"]]
    assert all(row["status"] == "passed" for row in results.values())

    log = git("log", "--reverse", "--format=%h %s", f"{TAG}..HEAD").splitlines()
    groups = ["Version updates", *(["Existing content"] if repair else []), "New material"]
    assert [line.split(" ", 1)[1] for line in log] == [f"{TAG}: {title}" for title in groups]
    shas = [line.split(" ", 1)[0] for line in log]
    assert "old API" in git("show", f"{shas[0]}:README.md")
    assert ("Run setup" in git("show", "HEAD~1:README.md")) == repair
    assert not git("ls-tree", "HEAD~1", "--", PAGE)
    assert "See README." in git("show", f"HEAD:{PAGE}") == (runner / PAGE).read_text()
    assert git("show", "HEAD:README.md") == (runner / "README.md").read_text()

    body = pr["body"].split("\n", 1)[1]
    summary = (release[0].parent / "summary").read_text()
    assert summary.endswith(body + "\n" + URL + "\n")
    assert "## Pending" not in body
    sections = body.split("\n\n## ")[1:]
    assert [section.splitlines()[0] for section in sections] == [
        f"{title} ({sha})" for title, sha in zip(groups, shas, strict=True)
    ]
    owners = [["pins"], *([["setup"]] if repair else []), [lesson, "extend"]]
    for section, keys in zip(sections, owners, strict=True):
        lines = section.splitlines()[2:]
        assert len(lines) == len(keys)
        for line, key in zip(lines, keys, strict=True):
            assert line.startswith(f"- `{key}` — ")
            assert "Passed " in line and "docs, pins, probe, pytest" in line
            if key != "pins":
                assert f"[source]({URL})" in line
    assert "run " + SAMPLE in sections[-1]


@pytest.mark.parametrize(
    ("initial", "replacement", "survives"),
    [
        ("Run setup", "Complete migration", False),
        ("Run setup", "Run setup\nComplete migration", True),
        ("Run setup", "Before migration\nRun setup\nComplete migration", True),
        ("Run setup\nCall API", "Heading\nRun setup\nNote\nCall API\nFooter", True),
        (
            "Run setup\nCall API",
            "Heading\nRun setup\nNote\nCall API\nRemember to Run setup and Call API.",
            True,
        ),
        ("Run setup\nCall API", "Remember to Run setup and Call API.", False),
    ],
    ids=["overwritten", "extended", "wrapped", "disjoint", "repeated-phrases", "phrases-only"],
)
def test_report_surviving_edits(release, monkeypatch, initial, replacement, survives):
    verified = Path.cwd()
    prs, results = run(
        release,
        monkeypatch,
        [
            edit("first", "README.md", "old API", initial),
            edit("second", "README.md", initial, replacement, depends_on=["first"]),
        ],
    )
    assert results["first"]["status"] == results["second"]["status"] == "passed"
    assert git("show", "HEAD:README.md") == (verified / "README.md").read_text()
    assert git("show", "HEAD:README.md").endswith(replacement + "\n")
    assert "old API" in git("show", "HEAD~1:README.md")
    body = prs[0]["body"].split("\n", 1)[1]
    assert (release[0].parent / "summary").read_text().endswith(body + "\n" + URL + "\n")
    sha = git("rev-parse", "--short", "HEAD").strip()
    section = body.split(f"## Existing content ({sha})\n\n")[1].split("\n\n")[0]
    assert ("- `first`" in section) == survives
    assert "- `second`" in section
    assert section.count(f"[source]({URL}) · Passed") == 1 + survives


@pytest.mark.parametrize(
    ("parent", "operations", "protected", "deleted", "contributors", "preserved"),
    [
        (
            "Top\nOne\nTwo\nEnd\n",
            [
                ("remove", "One\nTwo\n", ""),
                ("heading", "Top\n", "Heading\n"),
                ("restore", "End", "Two\nEnd"),
            ],
            [(0, 7)],
            {"Top", "One"},
            {"heading", "remove"},
            False,
        ),
        (
            "Top\nOne\nEnd\n",
            [("remove", "One\n", ""), ("heading", "Top\nEnd", "Header\nOne\nEnd")],
            [(0, 6)],
            {"Top"},
            {"heading"},
            False,
        ),
        (
            "Top\nOne\nTwo\nEnd\n",
            [("remove", "One\nTwo\n", ""), ("heading", "Top\nEnd", "Header\nTwo\nEnd")],
            [(0, 6)],
            {"Top", "One"},
            {"heading", "remove"},
            False,
        ),
        (
            "Top\nOne\nEnd\n",
            [("remove", "One\n", ""), ("extend", "Top\nEnd", "Top\nOne\nEnd\nLast")],
            [(11, 16)],
            set(),
            {"extend"},
            False,
        ),
        (
            "Top\nOne\nEnd\n",
            [
                ("remove", "One\n", ""),
                ("extend", "Top\nEnd", "Top\nOne\nEnd\nLast"),
                ("delete", "One\n", ""),
            ],
            [(7, 12)],
            {"One"},
            {"extend", "delete"},
            False,
        ),
        (
            "Run old setup\n",
            [("remove", "Run old setup", "Run setup")],
            [],
            {"Run old setup"},
            {"remove"},
            True,
        ),
        (
            "Top\nOne\nEnd\n",
            [("remove", "One\n", ""), ("copy", "End", "End\nOne")],
            [(8, 12)],
            {"One"},
            {"remove", "copy"},
            False,
        ),
        (
            "Top\nOne\nEnd\n",
            [("copy", "Top", "One")],
            [(0, 3)],
            {"Top"},
            {"copy"},
            True,
        ),
        (
            "One\nTwo\nEnd\n",
            [("rename", "One", "First"), ("move", "First\nTwo", "Two\nFirst")],
            [(0, 3), (4, 9)],
            {"One"},
            {"rename", "move"},
            True,
        ),
        (
            "One\nTwo\nEnd\n",
            [
                ("move", "One\nTwo", "Two\nOne"),
                ("heading", "End", "Last"),
                ("undo", "Two\nOne", "One\nTwo"),
            ],
            [(8, 12)],
            {"End"},
            {"heading"},
            False,
        ),
        (
            "One\nTwo\nEnd\n",
            [
                ("rename", "One", "First"),
                ("move", "First\nTwo", "Two\nFirst"),
                ("undo", "Two\nFirst", "First\nTwo"),
            ],
            [(0, 5)],
            {"One"},
            {"rename"},
            True,
        ),
        (
            "Original heading\nOne\nTwo\nRed\nGold\n",
            [
                ("move", "One\nTwo", "Two\nOne"),
                ("heading", "Original heading", "X"),
                ("swap", "Red\nGold", "Gold\nRed"),
                ("undo", "Gold\nRed", "Red\nGold"),
            ],
            [(0, 1), (2, 5), (6, 9)],
            {"Original heading"},
            {"heading", "move"},
            True,
        ),
        (
            "Title\nOld thing\nEnd\n",
            [
                ("rename", "Old", "Current"),
                ("heading", "Title", "Long heading"),
                ("detail", "thing", "item"),
            ],
            [(0, 12), (13, 20), (21, 25)],
            {"Old thing", "Title"},
            {"rename", "heading", "detail"},
            True,
        ),
        (
            "Title\nX\nEnd\n",
            [
                ("steps", "X", "One\nTwo"),
                ("heading", "Title", "Long heading"),
                ("repeat", "One\nTwo", "One\nTwo\nOne"),
            ],
            [(0, 12), (13, 20), (21, 25)],
            {"Title", "X"},
            {"steps", "heading", "repeat"},
            False,
        ),
        (
            "X\nTwo\nEnd\n",
            [("rename", "X", "First"), ("copy", "rst\nTwo", "zz\nTwo\nFirst")],
            [(0, 2), (2, 4), (8, 14)],
            {"X"},
            {"rename", "copy"},
            False,
        ),
    ],
    ids=[
        "shifted-restoration",
        "trailing-restoration",
        "partial-trailing-restoration",
        "restore-before-match",
        "delete-again-before-match",
        "inline-deletion",
        "copy-elsewhere",
        "duplicate",
        "move",
        "move-back",
        "renamed-move-back",
        "shifted-move-back",
        "shifted-inline",
        "shifted-ambiguous",
        "partial-copy",
    ],
)
def test_attribution(tmp_path, parent, operations, protected, deleted, contributors, preserved):
    edits = [edit(key, GUIDE, before, after) for key, before, after in operations]
    context = {"pins": {GUIDE: parent}, "inherited": edits[:1], "evidence": {"changes": [URL]}}
    plan = EditPlan(tmp_path, context, edits)
    for change in edits:
        plan.accept(plan.resolve(change))
    projections = [project(span) for span in plan.replacements()]
    assert net_changes(projections) == (protected, deleted, contributors)
    # The same sequence as a refresh of the first published edit.
    assert retains_changes(projections, {GUIDE: projections[0].span.content}) is preserved


@pytest.mark.parametrize(
    ("operations", "survivors"),
    [
        (
            [
                ("remove", "Step\nCall API", "Call API"),
                ("restore", "Call API", "Step\nCall API"),
                ("revise", "Run setup", "Check version"),
            ],
            ["revise"],
        ),
        (
            [("remove", "Step\nCall API", "Call API"), ("restore", "Call API", "Step\nCall API")],
            [],
        ),
        ([("remove", "Step\nCall API", "Call API")], ["remove"]),
        (
            [
                ("remove", "Step\nCall API", "Call API"),
                ("restore", "Call API", "Step\nCall API"),
                ("replace", "Step\nCall API", "New step\nCall API"),
            ],
            ["replace"],
        ),
        (
            [
                ("revise", "Run setup", "Check version"),
                ("remove", "Step\nCall API", "Call API"),
                ("restore", "Call API", "Step\nCall API"),
                ("replace", "Step\nCall API", "New step\nCall API"),
            ],
            ["revise", "replace"],
        ),
        (
            [
                ("remove", "Step\nCall API", "Call API"),
                ("heading", "= Steps", "= Revised steps"),
                ("restore", "Call API", "Step\nCall API"),
                ("delete", "Step\nCall API", "Call API"),
            ],
            ["heading", "delete"],
        ),
        (
            [
                ("other", "Step\nRun setup", "Run setup"),
                ("remove", "Step\nCall API", "Call API"),
                ("restore", "Call API", "Step\nCall API"),
            ],
            ["other"],
        ),
        (
            [("remove", "Step\nCall API\n", ""), ("restore", "Step\nRun", "Call API\nStep\nRun")],
            ["remove"],
        ),
        (
            [("remove", "Step\nCall API", "Call API"), ("copy", "Run setup", "Run setup\nStep")],
            ["remove", "copy"],
        ),
        (
            [
                ("insert", "Call API", "Call API\nTemporary"),
                ("undo", "Temporary\n", ""),
                ("revise", "Run setup", "Check version"),
            ],
            ["revise"],
        ),
        (
            [
                ("remove", "Step\nCall API", "Call API"),
                ("extend", "= Steps\nCall API", "= Steps\nStep\nCall API\nLast"),
                ("delete", "Step\nCall API", "Call API"),
            ],
            ["extend", "delete"],
        ),
    ],
    ids=[
        "restored",
        "cancelled",
        "deleted",
        "replaced",
        "replaced-after-revision",
        "deleted-again",
        "duplicate",
        "partial",
        "copy-elsewhere",
        "temporary",
        "delete-again-before-match",
    ],
)
@pytest.mark.parametrize(
    "release", [{STEPS: "= Steps\nStep\nCall API\nStep\nRun setup\n"}], indirect=True
)
def test_report_net_deletions(release, monkeypatch, operations, survivors):
    parent = git("show", f"HEAD:{STEPS}")
    expected = parent
    for _, before, after in operations:
        expected = expected.replace(before, after)
    edits = [edit(key, STEPS, before, after) for key, before, after in operations]
    prs, results = run(release, monkeypatch, edits)
    assert all(results[key]["status"] == "passed" for key, _, _ in operations)
    assert git("show", f"HEAD^:{STEPS}") == parent
    assert git("show", f"HEAD:{STEPS}") == expected
    body = prs[0]["body"].split("\n", 1)[1]
    assert (release[0].parent / "summary").read_text().endswith(body + "\n" + URL + "\n")
    if not survivors:
        assert git("log", "--format=%s", f"{TAG}..HEAD").splitlines() == [f"{TAG}: Version updates"]
        assert "## Existing content" not in body and "Explain " not in body
        return
    sha = git("rev-parse", "--short", "HEAD").strip()
    section = body.split(f"## Existing content ({sha})\n\n")[1].split("\n\n")[0]
    lines = section.splitlines()
    assert len(lines) == len(survivors)
    for line, key in zip(lines, survivors, strict=True):
        assert (
            line
            == f"- `{key}` — Explain {key} [source]({URL}) · Passed `docs, pins, probe, pytest`"
        )


@pytest.mark.parametrize("case", ["addition", "rename-only", "changed-dependency"])
def test_refresh_renamed_dependencies(release, service, monkeypatch, case):
    advice = edit("b", GUIDE, "Obsolete advice", "Follow setup", depends_on=["a"])
    pr = published_draft(release, service, monkeypatch, [setup_fix("a"), advice])
    before = docs.snapshot(pr)
    dependency = "a" if case == "changed-dependency" else "x"
    proposals = [
        setup_fix("x"),
        dict(advice, id="y", summary="Explain y", depends_on=[dependency]),
    ]
    if case == "addition":
        proposals.append(edit("z", GUIDE, "Retained text", "More advice", depends_on=["y"]))

    _, results = run(release, monkeypatch, proposals)
    intent = release[0] / "intent.json"
    if case == "changed-dependency":
        # The old name no longer identifies an accepted prerequisite.
        assert list(results) == ["pins", "x", "_prior_1", "y"]
        assert results["_prior_1"]["status"] == "passed"
        assert results["y"]["status"] == "unavailable" and results["y"]["reason"] == "a"
    else:
        expected = ["x", "y", "z"] if case == "addition" else ["x", "y"]
        assert list(results) == ["pins", *expected]
        assert all(row["status"] == "passed" for row in results.values())

    if case != "addition":
        assert docs.snapshot(pr) == before and service.head == before["head"]
        assert not service.pushes and not service.writes and not intent.exists()
        return

    assert json.loads(intent.read_text())["edits"] == [
        dict(proposals[0], depends_on=[]),
        *proposals[1:],
    ]
    assert service.pushes == [pr["head"]["sha"]]
    assert service.writes == [("PATCH", pr["body"])]
    assert "Run setup before the released API" in git("show", "HEAD:README.md")
    assert git("show", f"HEAD:{GUIDE}") == "= Heading\nFollow setup\nMore advice\n"
    for key in ("x", "y", "z"):
        assert pr["body"].count(f"- `{key}` — Explain {key} ") == 1
    assert "_prior_" not in pr["body"]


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
