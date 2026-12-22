"""Distribution and PyPI gates. All index responses are fixtures."""

import hashlib
import json
import subprocess
import tomllib
from unittest.mock import Mock

import pytest

from scripts.python_release import distributions as dist
from scripts.python_release import pypi
from scripts.python_release.candidate import validate_version
from scripts.python_release.consumers import next_minor
from scripts.python_release.evidence import pin_readme

VERSION = "1.2.3"
IDENTITY = {
    "version": VERSION,
    "tag": f"python-v{VERSION}",
    "sha": "a" * 40,
    "pr": 14,
    "notes_sha256": "b" * 64,
    "run_id": "15",
}
FILES = {name: hashlib.sha256(name.encode()).hexdigest() for name in dist.filenames(VERSION)}
PARTIAL = dict(list(FILES.items())[:1])
RECORD = dict(IDENTITY, files=FILES)
ABSENT = (404, b'{"message": "Not Found"}')


@pytest.mark.parametrize(
    "version", ["01.2.3", "1.02.3", "1.2.03", "1.2.3\u0664", "1", "1.2", "1.2.3rc1"]
)
def test_invalid_release_version(version):
    with pytest.raises(ValueError):
        validate_version(version, "python-v0.0.0", [])
    with pytest.raises(ValueError):
        next_minor(version)
    with pytest.raises(ValueError):
        dist.filenames(version)


@pytest.mark.parametrize(
    ("version", "cap"), [("0.0.1", "0.1"), ("0.9.0", "0.10"), ("1.0.0", "1.1")]
)
def test_release_version(version, cap):
    validate_version(version, "python-v0.0.0", [])
    assert next_minor(version) == cap
    assert dist.filenames(version) == {
        f"neo4j_agent_memory-{version}-py3-none-any.whl",
        f"neo4j_agent_memory-{version}.tar.gz",
    }


def index(files=FILES, *, project=dist.PROJECT, version=VERSION):
    urls = [
        {
            "filename": name,
            "digests": {"sha256": digest},
            "url": f"https://files.pythonhosted.org/packages/{name}",
        }
        for name, digest in files.items()
    ]
    return 200, json.dumps({"info": {"name": project, "version": version}, "urls": urls}).encode()


@pytest.fixture
def get(monkeypatch):
    stub = Mock()
    monkeypatch.setattr(pypi, "_get", stub)
    monkeypatch.setattr(pypi.time, "sleep", Mock())
    return stub


@pytest.mark.parametrize(
    ("response", "state"),
    [
        (ABSENT, "absent"),
        (index(), "match"),
        (index(PARTIAL), "partial"),
        (index({}), "partial"),
        (index(dict.fromkeys(FILES, "1" * 64)), "conflict"),
        (index(dict(FILES, extra="c" * 64)), "conflict"),
        (index(project="other"), "unknown"),
        (index(version="0.0.1"), "unknown"),
        ((404, b"<html>not found</html>"), "unknown"),
        ((200, b"{}"), "unknown"),
        ((200, b"broken"), "unknown"),
        ((503, b"busy"), "unknown"),
    ],
)
def test_index_states(get, response, state):
    get.return_value = response
    result = pypi.reconcile(RECORD)
    assert result["state"] == state
    assert result["expected"] == FILES
    assert get.call_args.args == ("pypi.org", "/pypi/neo4j-agent-memory/1.2.3/json")
    if state == "match":
        assert result["observed"] == FILES


def test_missing_original_digest_stops_before_lookup(get):
    with pytest.raises(ValueError, match="record"):
        pypi.reconcile(dict(RECORD, files=PARTIAL))
    get.assert_not_called()


def test_timeout_never_authorizes_upload(get):
    get.side_effect = TimeoutError("slow")
    assert pypi.reconcile(RECORD)["state"] == "unknown"
    assert get.call_count == 4


def test_wait_for_propagation(get):
    get.side_effect = [TimeoutError(), ABSENT, index(PARTIAL), index()]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "match"
    assert result["observed"] == FILES
    assert get.call_count == 4


def test_partial_then_missing_clears_stale_state_and_hashes(get):
    get.side_effect = [index(PARTIAL), ABSENT, ABSENT, ABSENT]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "unknown"
    assert result["observed"] is None
    assert result["detail"] == "PyPI has not confirmed publication"
    assert get.call_count == 4


def test_partial_then_timeout_clears_stale_state_and_hashes(get):
    get.side_effect = [
        index(PARTIAL),
        TimeoutError("slow"),
        TimeoutError("slow"),
        TimeoutError("slow"),
    ]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "unknown"
    assert result["observed"] is None
    assert result["detail"] == "slow"
    assert get.call_count == 4


def test_partial_then_match_advances_immediately(get):
    get.side_effect = [index(PARTIAL), index()]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "match"
    assert result["observed"] == FILES
    assert "detail" not in result
    assert get.call_count == 2


def test_partial_then_malformed_clears_stale_hashes(get):
    get.side_effect = [index(PARTIAL), (200, b"broken")]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "unknown"
    assert result["observed"] is None
    assert result["detail"].startswith("Invalid PyPI metadata:")
    assert get.call_count == 2


def test_partial_then_conflict_stops_with_latest_hashes(get):
    conflict = dict.fromkeys(FILES, "1" * 64)
    get.side_effect = [index(PARTIAL), index(conflict)]
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "conflict"
    assert result["observed"] == conflict
    assert "detail" not in result
    assert get.call_count == 2


def test_missing_after_upload_never_authorizes_another_upload(get):
    get.return_value = ABSENT
    result = pypi.reconcile(RECORD, after_upload=True)
    assert result["state"] == "unknown"
    assert result["observed"] is None
    assert get.call_count == 4


def test_download_rejects_substituted_metadata_before_fetch(get, tmp_path):
    get.return_value = index(dict.fromkeys(FILES, "1" * 64))
    with pytest.raises(ValueError, match="Expected"):
        pypi.download_verified(VERSION, FILES, tmp_path)
    assert get.call_count == 1


def test_download_only_original_bytes(get, tmp_path):
    get.side_effect = [index(), (200, b"changed")]
    with pytest.raises(ValueError, match="received"):
        pypi.download_verified(VERSION, FILES, tmp_path)
    assert not list(tmp_path.iterdir())
    get.side_effect = [index(), *((200, name.encode()) for name in FILES)]
    pypi.download_verified(VERSION, FILES, tmp_path)
    dist.verify_files(tmp_path, RECORD)


@pytest.mark.parametrize("change", ["changed", "missing", "extra", "symlink"])
def test_verify_exact_artifacts(tmp_path, change):
    for name in FILES:
        (tmp_path / name).write_bytes(name.encode())
    path = tmp_path / next(iter(FILES))
    if change == "changed":
        path.write_bytes(b"changed")
    elif change == "missing":
        path.unlink()
    elif change == "extra":
        (tmp_path / "extra").touch()
    else:
        path.unlink()
        path.symlink_to(tmp_path / path.name)
    with pytest.raises(ValueError, match="Expected"):
        dist.verify_files(tmp_path, RECORD)


@pytest.mark.parametrize(
    ("name", "version", "pin"),
    [
        ("other", VERSION, "==1.2.3"),
        (dist.PROJECT, "0.0.1", "==1.2.3"),
        (dist.PROJECT, VERSION, "==1.2.2"),
        (dist.PROJECT, VERSION, ""),
    ],
)
def test_bad_packaged_metadata(name, version, pin):
    readme = (
        "pip install neo4j-agent-memory==1.2.3\n"
        f"uvx --from 'neo4j-agent-memory[mcp,openai]{pin}' neo4j-agent-memory mcp"
    )
    with pytest.raises(ValueError):
        dist.check_metadata(f"Name: {name}\nVersion: {version}\n\n{readme}", VERSION, readme)


@pytest.mark.parametrize(
    "readme",
    [
        'pip install "neo4j-agent-memory[nams]==1.2.2"\nuvx --from neo4j-agent-memory==1.2.3',
        'pip install "neo4j-agent-memory[nams]"\nuvx --from neo4j-agent-memory==1.2.3',
        "> **Python release:** Use `neo4j-agent-memory==1.2.2`\npip install neo4j-agent-memory==1.2.3",
        "Python release: neo4j-agent-memory==1.2.3\npip install other==1.2.3",
        "Historical neo4j-agent-memory==1.2.3",
    ],
)
def test_invalid_current_instructions(readme):
    with pytest.raises(ValueError, match="pin|install examples"):
        dist.check_metadata(
            f"Name: {dist.PROJECT}\nVersion: {VERSION}\n\n{readme}", VERSION, readme
        )


def test_prepare_mixed_install_options():
    history = "Previously use `pip install neo4j-agent-memory==0.7.0`\n"
    readme = (
        "pip install neo4j-agent-memory==0.9.1\n"
        'Use `pip install --upgrade "neo4j-agent-memory[nams]==0.7.0"` here.\n'
        "pip install -U --index-url https://example.org/simple  "
        "'neo4j-agent-memory==0.8.0' other==0.7.0\n" + history
    )
    prepared = pin_readme(readme, "0.9.1")
    assert prepared == (
        "pip install neo4j-agent-memory==0.9.1\n"
        'Use `pip install --upgrade "neo4j-agent-memory[nams]==0.9.1"` here.\n'
        "pip install -U --index-url https://example.org/simple  "
        "'neo4j-agent-memory==0.9.1' other==0.7.0\n" + history
    )
    dist.check_metadata(f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n{prepared}", "0.9.1", prepared)


@pytest.mark.parametrize(
    "prefix",
    [
        'pip install --index-url "https://example.org/simple?a=1&b=2" ',
        "pip install 'neo4j-agent-memory[openai]==0.9.1' other==0.7.0 ",
    ],
)
def test_prepare_all_pip_requirements(prefix):
    readme = "pip install neo4j-agent-memory==0.9.1\n" + prefix
    stale = readme + '"neo4j-agent-memory[nams]==0.7.0"'
    with pytest.raises(ValueError, match="current install"):
        dist.check_metadata(f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n{stale}", "0.9.1", stale)
    prepared = pin_readme(stale, "0.9.1")
    assert prepared == readme + '"neo4j-agent-memory[nams]==0.9.1"'
    dist.check_metadata(f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n{prepared}", "0.9.1", prepared)


@pytest.mark.parametrize("pin", ["==0.7.0", "", ">=0.7.0", "==$VERSION"])
def test_reject_mixed_install_options(pin):
    readme = (
        "pip install neo4j-agent-memory==0.9.1\n"
        f'pip install --upgrade "neo4j-agent-memory[nams]{pin}"'
    )
    with pytest.raises(ValueError, match="pin|current install"):
        dist.check_metadata(f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n{readme}", "0.9.1", readme)
    if pin != "==0.7.0":
        with pytest.raises(ValueError, match="exact"):
            pin_readme(readme, "0.9.1")


@pytest.mark.parametrize(
    "command",
    [
        'pip install --upgrade \\\n  "neo4j-agent-memory[nams]{pin}" other==0.7.0',
        "uvx --from='neo4j-agent-memory[mcp,openai]{pin}' neo4j-agent-memory mcp",
        'uvx --isolated  --from "neo4j-agent-memory{pin}" neo4j-agent-memory mcp',
        "uvx --python 3.12 --from neo4j-agent-memory{pin} neo4j-agent-memory mcp",
        "uvx --isolated --python=3.12 --from neo4j-agent-memory{pin} neo4j-agent-memory mcp",
    ],
    ids=["continued-pip", "uvx-equals", "uvx-options", "uvx-python", "uvx-python-equals"],
)
def test_logical_install_pins(command):
    valid = "pip install neo4j-agent-memory==0.9.1\n"
    headers = f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n"
    stale = valid + command.format(pin="==0.7.0")
    with pytest.raises(ValueError, match="current install"):
        dist.check_metadata(headers + stale, "0.9.1", stale)

    prepared = pin_readme(stale, "0.9.1")
    assert prepared == valid + command.format(pin="==0.9.1")
    assert pin_readme(prepared, "0.9.1") == prepared
    dist.check_metadata(headers + prepared, "0.9.1", prepared)

    for pin in ("", ">=0.7.0"):
        invalid = valid + command.format(pin=pin)
        with pytest.raises(ValueError, match="exact"):
            pin_readme(invalid, "0.9.1")
        with pytest.raises(ValueError, match="exact"):
            dist.check_metadata(headers + invalid, "0.9.1", invalid)


@pytest.mark.parametrize("flag", ["--offline", "--quiet", "--isolated"])
def test_uvx_flag_before_launched_command(flag):
    argument = f"uvx {flag} other --from neo4j-agent-memory==0.7.0"
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(argument, "0.9.1")

    source = f"uvx {flag} --from neo4j-agent-memory==0.7.0 neo4j-agent-memory\n"
    prepared = pin_readme(source + argument, "0.9.1")
    assert prepared == source.replace("0.7.0", "0.9.1") + argument
    dist.check_metadata(f"Name: {dist.PROJECT}\nVersion: 0.9.1\n\n{prepared}", "0.9.1", prepared)


def test_historical_continued_install():
    command = "uvx --isolated \\\n  --from neo4j-agent-memory==0.7.0 neo4j-agent-memory"
    history = "Previously \\\n  " + command + "\n"
    unrelated = (
        "uvx --python 3.12 --from other==0.7.0 neo4j-agent-memory\n"
        "uvx --isolated other --from neo4j-agent-memory==0.7.0\n"
    )
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(history + unrelated, "0.9.1")
    assert pin_readme(history + unrelated + command, "0.9.1") == (
        history + unrelated + command.replace("0.7.0", "0.9.1")
    )


def test_previously_is_not_a_current_install():
    history = "Previously `pip install neo4j-agent-memory==0.9.1`"
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(history, "0.9.1")


def test_mismatched_packaged_readme():
    readme = "pip install neo4j-agent-memory==1.2.3"
    with pytest.raises(ValueError, match="description differs"):
        dist.check_metadata(
            f"Name: {dist.PROJECT}\nVersion: {VERSION}\n\n{readme}\nExtra text", VERSION, readme
        )


def test_build_and_validate_both_distributions(tmp_path, capfd):
    """Build real archives and install them in separate, disposable environments."""
    version = tomllib.loads((dist.ROOT / "pyproject.toml").read_text())["project"]["version"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dist.ROOT, text=True).strip()
    identity = dict(IDENTITY, sha=head, tag=f"python-v{version}", version=version)
    directory = tmp_path / "dist"
    record = dist.build(directory, **identity)
    installs = [
        line
        for line in capfd.readouterr().err.splitlines()
        if line.startswith(f"Verified {version} at ")
    ]
    assert len(installs) == len(set(installs)) == 2
    files = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in dist.filenames(version)
    }
    assert record == dict(identity, files=files)
    dist.verify_files(directory, record)
