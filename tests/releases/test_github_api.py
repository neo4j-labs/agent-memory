"""Check the release workflows' GitHub transports without live requests."""

import io
import json
import subprocess
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from scripts.python_release import github_api


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "workflow-token")
    calls = Mock()
    monkeypatch.setattr(github_api, "urlopen", calls.urlopen)
    monkeypatch.setattr(github_api.subprocess, "run", calls.run)
    return calls


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_json_request(transport, method):
    path = "pulls" if method == "POST" else "pulls?base=main&state=all"
    data = {"body": "界" * 65536, "draft": True} if method == "POST" else None
    transport.urlopen.return_value = io.BytesIO(b'{"number": 123}')

    assert github_api.request(path, data) == {"number": 123}

    (req,) = transport.urlopen.call_args.args
    transport.urlopen.assert_called_once_with(req, timeout=30)
    assert req.full_url == f"https://api.github.com/repos/neo4j-labs/agent-memory/{path}"
    assert req.get_method() == method
    assert req.get_header("Authorization") == "Bearer workflow-token"
    version = "2022-11-28" if method == "GET" else "2026-03-10"
    assert req.get_header("X-github-api-version") == version
    assert req.get_header("Content-type") == "application/json"
    assert req.data is None if method == "GET" else json.loads(req.data) == data
    transport.run.assert_not_called()


def test_update_docs_pr_body(transport, monkeypatch):
    monkeypatch.setattr(github_api, "REPOSITORY", "example/release-target")
    body = "a界é🙂" * 16384
    assert github_api.update_docs_pr_body(123, body) is None

    transport.run.assert_called_once()
    (command,) = transport.run.call_args.args
    assert command == [
        "gh",
        "api",
        "repos/example/release-target/pulls/123",
        "--hostname",
        "github.com",
        "--method",
        "PATCH",
        "--input",
        "-",
        "--silent",
    ]
    assert transport.run.call_args.kwargs["check"] is True
    assert json.loads(transport.run.call_args.kwargs["input"]) == {"body": body}
    transport.urlopen.assert_not_called()


def test_rejected_requests(transport):
    transport.urlopen.side_effect = HTTPError("pulls", 422, "Invalid", {}, None)
    with pytest.raises(HTTPError, match="422"):
        github_api.request("pulls", {"draft": True})

    transport.run.side_effect = subprocess.CalledProcessError(1, "gh")
    with pytest.raises(subprocess.CalledProcessError):
        github_api.update_docs_pr_body(123, "update")


@pytest.mark.parametrize("path", ["pulls/584", "commits/abc/pulls"])
def test_merge_identity_uses_pr_version(transport, path):
    def respond(request, timeout):
        # Only the old API exposes the merge SHA required by the gate and approval.
        legacy = request.get_header("X-github-api-version") == "2022-11-28"
        payload = {"merge_commit_sha": "a" * 40} if legacy else {}
        return io.BytesIO(json.dumps(payload).encode())

    transport.urlopen.side_effect = respond
    assert github_api.request(path)["merge_commit_sha"] == "a" * 40


def test_dispatch_keeps_run_id_api(transport):
    transport.urlopen.return_value = io.BytesIO(b'{"workflow_run_id": 42}')
    result = github_api.request("actions/workflows/ci-python.yml/dispatches", {"ref": "main"})
    assert result["workflow_run_id"] == 42
    assert transport.urlopen.call_args.args[0].get_header("X-github-api-version") == "2026-03-10"
