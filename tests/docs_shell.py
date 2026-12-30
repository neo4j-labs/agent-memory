"""The shell steps of the documentation examples. See docs/README.md."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import cache
from http.client import HTTPConnection
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TCK = ("run-relate.sh", "report.sh")


@cache
def attributes() -> dict[str, str]:
    source = (ROOT / "docs/antora.yml").read_text(encoding="utf-8")
    return {**yaml.safe_load(source)["asciidoc"]["attributes"], "checkout-dir": str(ROOT)}


def command(path: Path) -> str:
    """Expand the page's attributes, leaving shell variables like ${HOME} to sh."""
    text = path.read_text(encoding="utf-8")
    return re.sub(r"(?<!\$)\{([\w-]+)\}", lambda m: attributes()[m[1]], text)


def steps(folder: Path, run: tuple[str, ...], shell: tuple[str, ...]):
    """(step, script whose output to check). A wrapper takes its script's turn in run."""
    pending = iter(run)
    for name in shell:
        calls = re.findall(r"^[ \t]*python[ \t]+([\w.-]+\.py)(?=\s|$)", command(folder / name), re.M)
        if len(calls) > 1:
            raise ValueError(f"{folder / name}: use one snippet per Python script")
        if not calls:
            yield name, None
            continue
        for script in pending:
            if script == calls[0]:
                break
            yield script, script
        else:
            raise ValueError(f"{folder / name}: {calls[0]} missing from `run`, repeated or out of order")
        yield name, script
    for script in pending:
        yield script, script


def environment(cwd: Path, env: dict[str, str]) -> dict[str, str]:
    """Use this interpreter's python and pytest even outside an activated environment."""
    path = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
    return {**env, "HOME": str(cwd), "PATH": path}


def check_server(process: subprocess.Popen, port: int, token: str) -> None:
    """Use the token read by tokens.sh to ask the new server who we are."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert process.poll() is None, f"reference server exited with {process.returncode}"
        client = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            client.request("GET", "/v1/meta", headers={"Authorization": "Bearer " + token})
            response = client.getresponse()
            assert response.status == 200, f"GET /v1/meta returned {response.status}"
            info = json.load(response)
            assert info["agent_id"] == "desk" and info["users"] == ["sam"]
            return
        except ConnectionRefusedError:
            time.sleep(0.1)
        finally:
            client.close()
    raise AssertionError("reference server did not answer within 60 s")


@contextmanager
def reference_server(path: Path, cwd: Path, env: dict[str, str], token: str, stdin: str):
    """Start one foreground command. exec lets us stop and reap the server itself."""
    text = command(path).strip()
    args = shlex.split(text)
    assert "\n" not in text and args[args.index("--host") + 1] == "127.0.0.1"
    port = int(args[args.index("--port") + 1])
    with socket.socket() as probe:  # Do not mistake an existing listener for this server.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    with tempfile.TemporaryFile("w+", encoding="utf-8") as source:
        source.write(stdin)
        source.seek(0)
        process = subprocess.Popen(
            ["sh", "-ec", "exec " + text], cwd=cwd, env=env, stdin=source, start_new_session=True,
        )
    try:
        check_server(process, port, token)
        yield
        assert process.poll() is None, f"{path} stopped before the group finished"
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
