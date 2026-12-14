"""No GitHub, PyPI, model calls, tags or publishing, including the 0.8.0 path."""

import hashlib
import io
import json
import sys
import tarfile
import zipfile
from unittest.mock import Mock

import pytest

from scripts.python_release import distributions, pypi
from scripts.python_release import github_release as gh

NOTES = "  Reviewed 🐍\r\n\n- Keep this spacing.  \n"
SHA = "a" * 40
TAG = "python-v0.9.0"
URL = "https://github.com/neo4j-labs/agent-memory/releases/1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


class GitHub:
    def __init__(self):
        self.tags = {TAG: SHA, gh.HISTORICAL: gh.HISTORICAL_SHA, gh.PREVIOUS: gh.PREVIOUS_SHA}
        self.releases = []
        self.writes = []

    def __call__(self, method, endpoint, data=None):
        if method == "GET":
            if endpoint.startswith("/git/ref/tags/"):
                return {"object": {"type": "commit", "sha": self.tags[endpoint.split("/")[-1]]}}
            if endpoint == "/releases?per_page=100&page=1":
                return [{"tag_name": "unrelated"}] * 100
            if endpoint == "/releases?per_page=100&page=2":
                return self.releases
            assert endpoint == "/releases/1"
            return self.releases[0]
        self.writes.append((method, endpoint, data))
        if method == "POST" and endpoint == "/releases":
            assert data["draft"] and data["generate_release_notes"] is False
            assert data["make_latest"] == "false"
            self.releases.append(dict(data, assets=[], prerelease=False, id=1, html_url=URL))
            return self.releases[0]
        release = self.releases[0]
        if method == "PATCH":
            assert endpoint == "/releases/1" and data == {"draft": False}
            assert len(release["assets"]) == 2
            release.update(data)
            return release
        assert method == "POST" and endpoint.startswith("/releases/1/assets?name=")
        asset = {
            "name": endpoint.split("=")[1],
            "digest": "sha256:" + digest(data),
            "state": "uploaded",
        }
        release["assets"].append(asset)
        return asset


@pytest.fixture
def github(monkeypatch):
    server = GitHub()
    monkeypatch.setattr(gh, "_api", server)
    monkeypatch.setattr(pypi, "_get", Mock(side_effect=AssertionError("unexpected PyPI request")))
    return server


@pytest.fixture
def record(tmp_path, monkeypatch):
    files = {}
    for name in distributions.filenames("0.9.0"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = digest(path.read_bytes())

    def show(args):
        assert args == ["git", "show", f"{SHA}:{gh.NOTES}"]
        return NOTES.encode()

    monkeypatch.setattr(gh.subprocess, "check_output", show)
    monkeypatch.setattr(
        pypi, "lookup", lambda _version: {n: {"sha256": d} for n, d in files.items()}
    )
    return {
        "version": "0.9.0",
        "tag": TAG,
        "sha": SHA,
        "pr": 123,
        "notes_sha256": digest(NOTES.encode()),
        "run_id": "456",
        "files": files,
    }


def test_standalone_finish_rejected(github, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["github_release", "finish", "--record", "record.json", "--dist", "dist"]
    )
    with pytest.raises(SystemExit) as error:
        gh.main()
    assert error.value.code == 2
    assert "invalid choice: 'finish'" in capsys.readouterr().err
    assert not github.writes


def test_finish_verbatim_and_rerun(github, record, tmp_path):
    assert gh.finish(record, tmp_path) == URL
    (release,) = github.releases
    assert not release["draft"] and release["body"] == NOTES
    assert release["tag_name"] == TAG and release["target_commitish"] == SHA
    assert {a["name"]: a["digest"] for a in release["assets"]} == {
        n: "sha256:" + d for n, d in record["files"].items()
    }
    github.writes.clear()
    assert gh.finish(record, tmp_path) == URL
    assert not github.writes


@pytest.mark.parametrize("draft", [False, True])
def test_resume_missing_only(github, record, tmp_path, draft):
    gh.finish(record, tmp_path)
    (release,) = github.releases
    release["draft"] = draft
    missing = release["assets"].pop()
    github.writes.clear()
    assert gh.finish(record, tmp_path) == URL
    assert github.writes[0][1].endswith("?name=" + missing["name"])
    assert len(github.writes) == 1 + draft
    assert not release["draft"]


@pytest.mark.parametrize(
    "change", ["body", "target_commitish", "digest", "extra", "duplicate", "incomplete"]
)
def test_conflict_preserves_edits_before_any_writes(github, record, tmp_path, change):
    gh.finish(record, tmp_path)
    (release,) = github.releases
    release["draft"] = True
    assets = release["assets"]
    assets.pop()
    if change in ("body", "target_commitish"):
        release[change] = "edited"
    elif change == "digest":
        assets[0]["digest"] = "sha256:" + "0" * 64
    elif change == "incomplete":
        assets[0]["state"] = "starter"
    else:
        assets.append(dict(assets[0], name="extra") if change == "extra" else assets[0])
    github.writes.clear()
    with pytest.raises(ValueError, match="Conflicting"):
        gh.finish(record, tmp_path)
    assert not github.writes


@pytest.mark.parametrize("change", ["tag", "file", "pypi", "record", "notes"])
def test_bad_evidence_stops(github, record, tmp_path, change, monkeypatch):
    if change == "tag":
        github.tags[TAG] = "b" * 40
    elif change == "file":
        (tmp_path / next(iter(record["files"]))).write_bytes(b"changed")
    elif change == "pypi":
        monkeypatch.setattr(pypi, "lookup", lambda _version: {"other": {"sha256": "b" * 64}})
    elif change == "record":
        record["run_id"] = ""
    else:
        record["notes_sha256"] = "c" * 64
    with pytest.raises(ValueError):
        gh.finish(record, tmp_path)
    assert not github.writes


@pytest.fixture
def historical(monkeypatch):
    def git(*args):
        if args[0] == "rev-parse":
            return {
                f"refs/tags/{gh.HISTORICAL}^{{commit}}": gh.HISTORICAL_SHA,
                f"refs/tags/{gh.PREVIOUS}^{{commit}}": gh.PREVIOUS_SHA,
            }[args[1]]
        if args[0] == "show":
            assert args[1] == f"{gh.HISTORICAL_SHA}:CHANGELOG.md"
            return "## [0.8.0] - 2026-10-22\n\nTagged fix.\n\n## [0.7.0]\nPrevious release."
        assert f"{gh.PREVIOUS_SHA}..{gh.HISTORICAL_SHA}" in args
        assert args[args.index("--") + 1 :] == gh.PYTHON
        return SHA

    monkeypatch.setattr(gh, "git", git)

    def index(bad="", corrupt=False):
        archives = {}
        stem = "neo4j_agent_memory-0.8.0"
        for name in distributions.filenames("0.8.0"):
            buf = io.BytesIO()
            version = "0.7.0" if bad and name.endswith(bad) else "0.8.0"
            data = f"Name: neo4j-agent-memory\nVersion: {version}\n\n".encode()
            if name.endswith(".whl"):
                with zipfile.ZipFile(buf, "w") as wheel:
                    wheel.writestr(f"{stem}.dist-info/METADATA", data)
            else:
                with tarfile.open(fileobj=buf, mode="w:gz") as sdist:
                    info = tarfile.TarInfo(f"{stem}/PKG-INFO")
                    info.size = len(data)
                    sdist.addfile(info, io.BytesIO(data))
            archives[name] = buf.getvalue()

        def get(host, path):
            if host == "pypi.org":
                assert path == "/pypi/neo4j-agent-memory/0.8.0/json"
                urls = [
                    {
                        "filename": name,
                        "digests": {"sha256": digest(data)},
                        "url": f"https://files.pythonhosted.org/{name}",
                    }
                    for name, data in archives.items()
                ]
                return 200, json.dumps(
                    {"info": {"name": distributions.PROJECT, "version": "0.8.0"}, "urls": urls}
                ).encode()
            assert host == "files.pythonhosted.org"
            return 200, b"changed" if corrupt else archives[path[1:]]

        monkeypatch.setattr(pypi, "_get", get)

    index()
    return index


def test_historical_preview_and_draft_only(github, historical, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["github_release", "recover-080"])
    gh.main()
    preview = capsys.readouterr().out
    assert not github.writes
    assert "Maintainer review required" in preview
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--create-draft"])
    gh.main()
    (release,) = github.releases
    assert release["draft"] and release["tag_name"] == gh.HISTORICAL
    assert release["body"] in preview and "Tagged fix" in release["body"]
    assert "Previous release" not in release["body"] and SHA in release["body"]
    assert gh.PREVIOUS in release["body"] and "cannot prove which source commit" in release["body"]
    assert len(release["assets"]) == 2
    assert all(a["digest"][7:] in preview for a in release["assets"])
    assert [method for method, _, _ in github.writes] == ["POST"] * 3


@pytest.mark.parametrize(
    "bad", [".whl", ".tar.gz", "corrupt", "tag", "previous", "existing", "draft"]
)
def test_historical_refuses_invalid_or_existing(github, historical, bad):
    if bad in ("existing", "draft"):
        github.releases.append(
            {"tag_name": gh.HISTORICAL, "html_url": URL, "draft": bad == "draft"}
        )
    elif bad in ("tag", "previous"):
        github.tags[gh.HISTORICAL if bad == "tag" else gh.PREVIOUS] = "d" * 40
    else:
        historical(bad, corrupt=bad == "corrupt")
    with pytest.raises(ValueError):
        gh.recover_080(create_draft=True)
    assert not github.writes
