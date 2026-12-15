"""Exercise independent documentation replay across disposable runner checkouts."""

import json
from pathlib import Path

import pytest

from scripts.python_release import candidate
from scripts.python_release import docs_followup as docs
from scripts.python_release.docs_plan import EditPlan
from scripts.python_release.evidence import git
from tests.releases.docs_support import GUIDE, PAGE, TAG, new_lesson, published_draft, run
from tests.releases.docs_support import package as package
from tests.releases.docs_support import release as release
from tests.releases.docs_support import service as service
from tests.releases.test_consumers import URL, edit


def test_reconstruct_surviving_prefix(release, service, monkeypatch):
    unavailable = edit("later", GUIDE, "Retained text", "More", requires=["NO_SERVICE"])
    pr = published_draft(release, service, monkeypatch, [new_lesson(), unavailable])
    verifier = Path.cwd()
    plans = {}
    accept = EditPlan.accept

    def capture(plan, resolved):
        accept(plan, resolved)
        plans[plan.root] = plan

    monkeypatch.setattr(EditPlan, "accept", capture)
    # The first edit fails only when the extension is present. Omitting it
    # moves the extension back to its original position on the inherited page.
    omit = edit("omit", PAGE, "= Check", "= Check\nTemporary note")
    omit["files"].append(
        {
            "path": "examples/second.py",
            "before": "print(0)",
            "after": f"from pathlib import Path\nassert 'See README.' not in Path(__file__).parents[1].joinpath({PAGE!r}).read_text()",
        }
    )
    output = "Expected output is 0.9.0"
    extension = edit("extend", PAGE, output, output + "\nSee README.")
    _, results = run(
        release,
        monkeypatch,
        [
            omit,
            edit("dependent", GUIDE, "Retained text", "Temporary advice", depends_on=["omit"]),
            edit("repair", "README.md", "old API", "released API"),
            extension,
        ],
    )
    assert results["omit"]["status"] == "failed"
    assert results["dependent"]["status"] == "unavailable"
    assert "digests" not in results["omit"] and "digests" not in results["dependent"]
    verified, written = plans[verifier], plans[Path.cwd()]
    assert verified is not written and verified.pinned == written.pinned
    assert list(written.edits) == ["_prior_0", "repair", "extend"]
    assert verified.edits == written.edits
    assert written.pinned[PAGE] is None
    assert written.pinned["README.md"] == "pip install neo4j-agent-memory==0.9.0\nold API\n"
    assert GUIDE not in written.latest and "examples/second.py" not in written.latest
    created, extended = [file for file in written.replacements() if file.path == PAGE]
    assert created.original is None and created.inherited
    assert extended.original == created.content and not extended.inherited
    assert extended.start == created.content.index(output)
    assert extended.group == created.group == "new"
    assert extended.content == created.content.replace(output, output + "\nSee README.")
    for key, paths in written.checked_paths():
        for path in paths:
            text = written.content(path)
            assert (
                git("show", f"HEAD:{path}").encode()
                == (verifier / path).read_bytes()
                == text.encode()
            )
            assert results[key]["digests"][path] == candidate.digest(text)
    assert git("log", "--reverse", "--format=%s", f"{TAG}..HEAD").splitlines() == [
        f"{TAG}: {title}" for title in docs.GROUPS.values()
    ]
    assert not git("ls-tree", "HEAD~1", "--", PAGE)
    body = pr["body"].split("\n", 1)[1]
    changes, pending = body.split("## Pending")
    existing, new = changes.split("## New material")
    assert "`repair`" in existing and "`extend`" not in existing
    assert "`_prior_0`" in new and "`extend`" in new and "`repair`" not in new
    assert "Explain omit" in pending and "Explain dependent" in pending
    assert "Explain omit" not in changes and "Explain dependent" not in changes
    assert service.pushes == [service.head] and service.writes == [("PATCH", pr["body"])]
    assert (release[0].parent / "summary").read_text().endswith(body + "\n" + URL + "\n")


def test_reject_commit_with_different_bytes(release, service, monkeypatch):
    directory, prs = release
    verifier = Path.cwd()
    # A clean filter can change what Git records without changing the worktree.
    (directory.parent / "writer/.gitattributes").write_text("README.md text eol=lf\n")
    change = edit("repair", "README.md", "old API", "released API\r\nSee examples.")
    run(release, monkeypatch, [change])
    verified = (verifier / "README.md").read_bytes()
    assert b"\r\n" in verified and Path("README.md").read_bytes() == verified
    assert not prs and not service.pushes and not service.writes
    assert not (directory / "intent.json").exists()
    assert "replay differs from verification" in (directory.parent / "summary").read_text()


@pytest.mark.parametrize("fault", ["evidence", "dependency", "excerpt", "digest", "pins"])
def test_writer_refuses_inconsistent_pass(release, service, monkeypatch, fault):
    change = edit("repair", "README.md", "old API", "released API")
    if fault == "evidence":
        change["evidence"] = ["not a reviewed change"]
    elif fault == "dependency":
        change["depends_on"] = ["missing"]
    elif fault == "excerpt":
        change["files"][0]["before"] = "not in the README"
    verify = docs.verify

    def altered_checks(directory, context, edits):
        verify(directory, context, edits)
        path = directory / "results.json"
        results = json.loads(path.read_text())
        digest = candidate.digest("pip install neo4j-agent-memory==0.9.0\nreleased API\n")
        # Even a passing claim with matching final digests cannot supply
        # different evidence, file choices, replacement text or prerequisites.
        results["pins"]["digests"]["README.md"] = digest
        if fault == "pins":
            results["pins"]["status"] = "failed"
        results["repair"].update(
            status="passed",
            digests={"README.md": "wrong" if fault == "digest" else digest},
            evidence=[URL],
            files=edit("ignored", "README.md", "old API", "released API")["files"],
            group="new",
            depends_on=[],
        )
        path.write_text(json.dumps(results))

    monkeypatch.setattr(docs, "verify", altered_checks)
    prs, _ = run(release, monkeypatch, [change])
    assert not prs and not service.pushes and not service.writes
    assert not (release[0] / "intent.json").exists()
    assert "Preserved the previous state" in (release[0].parent / "summary").read_text()
