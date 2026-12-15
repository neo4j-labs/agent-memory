"""README install instructions must agree during preparation and package validation."""

import re
from pathlib import Path

import pytest

from scripts.python_release.consumers import read_consumer_version, update_pins
from scripts.python_release.distributions import check_metadata
from scripts.python_release.evidence import pin_readme, recognize_installs

CURRENT = "pip install neo4j-agent-memory==0.9.1\n"
OPERAND = "neo4j-agent-memory==0.8.0"
HEADERS = "Name: neo4j-agent-memory\nVersion: 0.9.1\n\n"


@pytest.mark.parametrize(
    "command",
    [
        "## Install `pip install neo4j-agent-memory{pin}`",
        "uvx --with neo4j-agent-memory{pin} tool",
        "uvx --with=neo4j-agent-memory{pin} tool",
        "pip install neo4j-agent-\\\nmemory{pin}",
        'uvx --with other --with="Neo4j_Agent_\\\r\nMemory[mcp]{pin}" tool',
        "pip install NEO4J-AGENT-MEMORY{pin}",
        "pip install neo4j_agent_memory{pin}",
        "uvx --from Neo4j-Agent-Memory{pin} tool",
        'uvx --from="Neo4J..Agent_-Memory[mcp]{pin}" tool',
        'pip "install" neo4j-agent-memory{pin}',
        ".venv/bin/pip install neo4j-agent-memory{pin}",
        ".venv/bin/uvx --from neo4j-agent-memory{pin} tool",
        '"my venv/bin/uvx" "--python" 3.12 "--from=neo4j-agent-memory{pin}" tool',
        "python -m pip --quiet install neo4j-agent-memory{pin}",
        "pip --timeout 30 --quiet install -U 'neo4j-agent-memory[nams]{pin}'",
        "pip install --index-url https://example.org/simple#mirror neo4j-agent-memory{pin}",
        'pip install -i "https://example.org/?a=1&b=2#mirror" "neo4j-agent-memory{pin}"',
        "uvx --index https://example.org/simple#mirror --from=neo4j-agent-memory{pin} tool",
        'pip install "neo4j-agent-memory[nams]"{pin}',
        'uvx --from="neo4j-agent-memory[mcp]"{pin} tool',
        'pip install "neo4j-agent-memory"{pin}',
        "uvx --from neo4j-'agent-memory''{pin}' tool",
    ],
    ids=[
        "markdown-heading",
        "uvx-with",
        "uvx-with-equals",
        "continued-name",
        "continued-quoted-with",
        "uppercase",
        "underscores",
        "uvx-mixed-case",
        "uvx-repeated-separators",
        "quoted-install",
        "pip-path",
        "uvx-path",
        "quoted-uvx-path-and-options",
        "python-quiet",
        "pip-timeout",
        "fragment",
        "quoted-fragment",
        "uvx-fragment",
        "pip-quoted-extras",
        "uvx-quoted-extras",
        "pip-quoted-name",
        "uvx-split-name",
    ],
)
def test_current_install(command):
    stale = CURRENT + command.format(pin="==0.7.0")
    with pytest.raises(ValueError, match="current install"):
        check_metadata(HEADERS + stale, "0.9.1", stale)

    prepared = pin_readme(stale, "0.9.1")
    assert prepared == CURRENT + command.format(pin="==0.9.1")
    assert pin_readme(prepared, "0.9.1") == prepared
    check_metadata(HEADERS + prepared, "0.9.1", prepared)

    for pin in ("", ">=0.7.0", "==$VERSION"):
        invalid = CURRENT + command.format(pin=pin)
        with pytest.raises(ValueError, match="exact"):
            pin_readme(invalid, "0.9.1")
        with pytest.raises(ValueError, match="exact"):
            check_metadata(HEADERS + invalid, "0.9.1", invalid)


def test_normalized_install_text():
    unchanged = (
        "pip install neo4j_agent_memory_tools==0.8.0\n"
        "Previously use `pip install Neo4j.Agent.Memory==0.8.0`.\n"
    )
    stale = CURRENT + "pip install neo4j_agent_memory==0.8.0\n" + unchanged
    with pytest.raises(ValueError, match="current install"):
        check_metadata(HEADERS + stale, "0.9.1", stale)
    prepared = pin_readme(stale, "0.9.1")
    assert prepared == CURRENT + "pip install neo4j_agent_memory==0.9.1\n" + unchanged
    assert pin_readme(prepared, "0.9.1") == prepared
    check_metadata(HEADERS + prepared, "0.9.1", prepared)


def test_preserve_install_text():
    template = (
        "> **Python release:** Use `neo4j-agent-memory=={version}` here.\n"
        "Previously use `pip --quiet install neo4j-agent-memory==0.7.0`.\n"
        "Here's `python -m pip --log 'my log; file' install  \\\n"
        '  "neo4j-agent-memory[nams]=={version}" other==0.7.0  '
        "'neo4j-agent-memory=={version}'` here.\n"
        "pip install neo4j-agent-memory=={version} # neo4j-agent-memory>=0.7.0\n"
        "pip install other # pip install neo4j-agent-memory==0.7.0\n"
    )
    assert pin_readme(template.format(version="0.7.0"), "0.9.1") == template.format(version="0.9.1")


def test_release_pin_with_inline_install():
    template = (
        "> **Python release:** Use `neo4j-agent-memory{pin}` with "
        "`pip install neo4j-agent-memory==0.9.1`.\n"
    )
    stale = template.format(pin="==0.8.0")
    with pytest.raises(ValueError, match="current install"):
        check_metadata(HEADERS + stale, "0.9.1", stale)
    prepared = pin_readme(stale, "0.9.1")
    assert prepared == template.format(pin="==0.9.1")
    check_metadata(HEADERS + prepared, "0.9.1", prepared)
    with pytest.raises(ValueError, match="exact"):
        pin_readme(template.format(pin=""), "0.9.1")


def _recognized_commands(text):
    return [command for span in recognize_installs(text) for command in span.commands]


@pytest.mark.parametrize(
    "template",
    [
        '".venv/bin/python3.12" -m pip -q --log "{operand}" --timeout=30 '
        "install -U -i={operand} -t {operand} 'neo4j-agent-memory=={version}'",
        "uv pip --quiet install --upgrade --log={operand} --target {operand} "
        '--extra-index-url={operand} -- \\\r\n  "Neo4j_Agent.Memory[nams]=={version}" # {operand}',
        "pip --log install install neo4j-agent-memory=={version} --index-url {operand} "
        "--timeout 20 --quiet --target=dir neo4j-agent-memory=={version}",
        ".venv/bin/uvx -q --isolated -p {operand} --index={operand} "
        '--from="neo4j-agent-memory[mcp]=={version}" \\\r\n  --with neo4j-agent-memory=={version} '
        "tool --from {operand} --with={operand} --unknown",
        "uvx --quiet --offline --python={operand} --with-requirements {operand} "
        "--from 'neo4j-agent-memory=={version}' --with=neo4j-agent-memory=={version} "
        "-- tool --with {operand} # --from {operand}",
    ],
    ids=["python-aliases", "uv-pip-end", "pip-log-install", "uvx-tool", "uvx-end"],
)
def test_install_option_ownership(tmp_path, template):
    stale = template.format(operand=OPERAND, version="0.8.0") + "\r\n"
    expected = template.format(operand=OPERAND, version="0.9.1") + "\r\n"
    (command,) = _recognized_commands(stale)
    assert command.kind == "install"
    assert command.versions == tuple(match.span() for match in re.finditer(r"0\.9\.1", expected))
    assert pin_readme(stale, "0.9.1") == expected

    page = tmp_path / "README.md"
    page.write_bytes(stale.encode())
    assert update_pins(tmp_path, "0.9.1") == ["README.md"]
    assert page.read_bytes() == expected.encode()


def test_uvx_launched_arguments():
    command = (
        "uvx --quiet --python 3.12 --from='neo4j-agent-memory[mcp]=={version}' "
        "tool --from neo4j-agent-memory==0.7.0 pip install neo4j-agent-memory\n"
    )
    assert pin_readme(command.format(version="0.7.0"), "0.9.1") == command.format(version="0.9.1")


def test_uvx_with_boundaries():
    unchanged = (
        "uvx --with-requirements neo4j-agent-memory --python neo4j-agent-memory "
        "--with neo4j-agent-memory-tools tool --with neo4j-agent-memory\n"
        "uvx -- --with=neo4j-agent-memory\n"
        "pip install neo4j-agent-\\\n memory\n"
        "Previously use uvx --with neo4j-agent-\\\nmemory tool\n"
    )
    template = (
        CURRENT + unchanged + "uvx --with neo4j-agent-memory=={version} "
        "--with=neo4j-agent-memory=={version}\\\n tool # --with neo4j-agent-memory\n"
    )
    prepared = pin_readme(template.format(version="0.7.0"), "0.9.1")
    assert prepared == template.format(version="0.9.1")
    check_metadata(HEADERS + prepared, "0.9.1", prepared)


@pytest.mark.parametrize(
    "command",
    [
        "pip install other \\\n# neo4j-agent-memory==0.7.0",
        "pip install other \\\n&& echo neo4j-agent-memory==0.7.0",
        "pip install neo4j-agent-memory==0.9.1\\\r\n&& echo neo4j-agent-memory==0.7.0",
    ],
    ids=["comment", "separator", "adjacent-separator"],
)
def test_continued_command_boundaries(command):
    text = CURRENT + command
    assert pin_readme(text, "0.9.1") == text
    check_metadata(HEADERS + text, "0.9.1", text)


@pytest.mark.parametrize("path", ["README.md", "docs/modules/ROOT/pages/setup.adoc"])
def test_shared_install_rewrite(tmp_path, path):
    protected = (
        "uvx tool --from neo4j-agent-memory==0.8.0 'Install Python 0.8.0'\r\n"
        "pip install other==0.8.0 # neo4j-agent-memory==0.8.0\n"
        "pip install other # use `neo4j-agent-memory==0.8.0`\n"
        "```bash\n# Install `pip install neo4j-agent-memory==0.8.0`\n```\n"
        "## Previously `pip install neo4j-agent-memory==0.8.0`\n"
        "uvx tool 'use `neo4j-agent-memory==0.8.0`'\n"
    )
    template = (
        CURRENT
        + "## Install `pip install neo4j-agent-memory=={version}`\n"
        + "pip install Neo4J_Agent.Memory=={version}\n"
        + 'uvx --with  "neo4j-agent-\\\r\nmemory[mcp]=={version}" tool '
        + "--from neo4j-agent-memory==0.8.0\r\n"
        + protected
    )
    stale = template.format(version="0.8.0")
    expected = template.format(version="0.9.1")
    assert pin_readme(stale, "0.9.1") == expected
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(protected, "0.9.1")

    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    untouched = (
        page.with_name("protected" + page.suffix)
        if path.endswith(".adoc")
        else tmp_path / "examples/protected.md"
    )
    untouched.parent.mkdir(parents=True, exist_ok=True)
    untouched.write_bytes(protected.encode())
    unpinned = "pip install neo4j-agent-memory\n"
    prose = (
        "Use the published `neo4j-agent-memory=={version}` package "
        "with `uvx tool --from neo4j-agent-memory==0.8.0`.\n"
    )
    page.write_bytes((stale + unpinned + prose.format(version="0.8.0")).encode())

    before = page.read_bytes()
    assert update_pins(tmp_path, "0.9.1", check=True) == [path]
    assert page.read_bytes() == before
    assert update_pins(tmp_path, "0.9.1") == [path]
    assert page.read_bytes() == (expected + unpinned + prose.format(version="0.9.1")).encode()
    assert untouched.read_bytes() == protected.encode()
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")


LISTINGS = pytest.mark.parametrize(
    ("path", "opening", "closing"),
    [
        ("README.md", "```sh", "```"),
        ("docs/modules/ROOT/pages/setup.adoc", "[source,bash]\n----", "----"),
    ],
    ids=["markdown", "asciidoc"],
)


@pytest.mark.parametrize(
    ("path", "opening", "short", "closing", "shell", "end"),
    [
        ("README.md", "````PyThOn title", "```", "````", "~~~Sh", "~~~"),
        ("README.md", "~~~~ text", "~~~", "~~~~~", "```BASH", "```"),
        (
            "docs/modules/ROOT/pages/setup.adoc",
            "[source, PyThOn,linenums]\r\n------",
            "----",
            "------",
            "[source,BaSh]\n----",
            "----",
        ),
    ],
    ids=["markdown-python", "markdown-text", "asciidoc-python"],
)
def test_literal_listing(tmp_path, path, opening, short, closing, shell, end):
    command = f"pip install {OPERAND}\r\n"
    literal = (
        f'{opening}\r\nmessage = """\r\n{short}\n{command}'
        f"uvx --from {OPERAND} tool\n"
        "pip install neo4j-agent-memory>=0.8.0\n"
        f"sudo pip install {OPERAND}\n"
        f"# Use `{OPERAND}`\nInstall Python 0.8.0\n"
        f'"""\r\nPreviously \\\r\n{closing}\r\n'
    )
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(literal, "0.9.1")
    with pytest.raises(ValueError, match="Missing current install"):
        check_metadata(HEADERS + literal, "0.9.1", literal)

    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(literal.encode())
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")
    assert page.read_bytes() == literal.encode()

    prefix = "Previously \\\n" + literal
    active = f"{shell}\n{command}uvx --from {OPERAND} tool\n{end}\n{command}"
    stale = prefix + active
    expected = prefix + active.replace("0.8.0", "0.9.1")
    with pytest.raises(ValueError, match="current install"):
        check_metadata(HEADERS + stale, "0.9.1", stale)
    assert pin_readme(stale, "0.9.1") == expected
    check_metadata(HEADERS + expected, "0.9.1", expected)

    page.write_bytes(stale.encode())
    assert update_pins(tmp_path, "0.9.1", check=True) == [path]
    assert page.read_bytes() == stale.encode()
    assert update_pins(tmp_path, "0.9.1") == [path]
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")
    assert page.read_bytes() == expected.encode()


@LISTINGS
def test_mcp_json_listing(tmp_path, path, opening, closing):
    opening = opening.replace("bash", "json").replace("sh", "json")
    template = (
        f'{opening}\n{{\n  "command": "uvx",\n'
        '  "args": ["--from", "neo4j-agent-memory[mcp]==VERSION", "tool"],\n'
        f'  "description": "pip install {OPERAND}"\n}}\n{closing}\n'
    )
    text = template.replace("VERSION", "0.8.0")
    assert pin_readme(CURRENT + text, "0.9.1") == CURRENT + text
    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(text.encode())
    assert update_pins(tmp_path, "0.9.1") == [path]
    assert page.read_bytes() == template.replace("VERSION", "0.9.1").encode()


@LISTINGS
@pytest.mark.parametrize(
    "command",
    [
        "echo pip install {operand}",
        "echo uvx --from {operand} tool",
        "pip install --target {operand} other",
        "pip install --target={operand} other",
        "python -I -m pip show {operand}",
        "python -mpip show {operand}",
        "python -Im pip install --target {operand} other",
        "python -c pass -mpip install {operand}",
        "python -Wignore -m other pip install {operand}",
        "python -m pip --log install show {operand}",
        "pip show install {operand}",
        "pip -- install {operand}",
        "uvx -- --from {operand}",
        "uvx --offline tool --unknown --with={operand}",
        "uv --quiet pip show install {operand}",
        "uv --quiet pip install --target {operand} other",
        "pip3 show {operand}",
        "uvx --python {operand} tool --with {operand}",
        "uvx --python={operand} tool --from {operand}",
    ],
    ids=[
        "echo",
        "echo-uvx",
        "target",
        "target-equals",
        "python-show",
        "python-attached-show",
        "python-cluster-target",
        "python-script-args",
        "python-other-module",
        "log",
        "show",
        "pip-global-end",
        "uvx-end",
        "uvx-tool-options",
        "uv-global-show",
        "uv-global-target",
        "pip3-show",
        "python",
        "python-equals",
    ],
)
def test_not_an_install(tmp_path, path, opening, closing, command):
    text = f"{opening}\n{command.format(operand=OPERAND)}\n{closing}\n"
    (result,) = _recognized_commands(text)
    assert result.kind == "non-install"
    assert result.versions == ()
    with pytest.raises(ValueError, match="Missing current install"):
        pin_readme(text, "0.9.1")
    with pytest.raises(ValueError, match="Missing current install"):
        check_metadata(HEADERS + text, "0.9.1", text)
    assert pin_readme(CURRENT + text, "0.9.1") == CURRENT + text
    check_metadata(HEADERS + CURRENT + text, "0.9.1", CURRENT + text)

    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes((CURRENT + text).encode())
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")
    assert page.read_bytes() == (CURRENT + text).encode()


@LISTINGS
@pytest.mark.parametrize(
    "command",
    [
        "echo pip install {operand} && pip install {sdk}",
        "pip install --target {operand} {sdk}",
        "pip install --target={operand} {sdk}",
        "pip show install {operand}; .venv/bin/python -m pip install {sdk}",
        "uvx --python={operand} --with {sdk} tool --from {operand}",
        "uvx --python {operand} --from={sdk} tool --with {operand}",
        "uv pip install {sdk}",
        "uv --quiet pip install {operand}",
        "uv --directory ./env pip install {operand}",
        "sudo pip install {operand}",
        "env UV_OFFLINE=1 uvx --with={operand} tool",
        "pip3 install {operand}",
        ".venv/bin/pip3.12 install {operand}",
        "python -I -m pip install {operand}",
        "python -mpip install {operand}",
        "python3 -Im pip install {operand}",
        "python3.12 -BImpip install {operand}",
        "python -IW ignore -mpip install {operand}",
        ".venv/bin/python3 -X dev -m pip install {operand}",
        "pip install --unknown {operand}",
        "uvx --unknown other --from {operand} tool",
    ],
    ids=[
        "separator",
        "target",
        "target-equals",
        "show",
        "with",
        "from",
        "uv-pip",
        "uv-global-option",
        "uv-directory",
        "wrapped-pip",
        "wrapped-uvx",
        "pip3",
        "versioned-pip-path",
        "python-isolated",
        "python-attached-module",
        "python-cluster",
        "python-cluster-attached",
        "python-cluster-value",
        "python-option-value",
        "unknown-pip",
        "unknown-uvx",
    ],
)
def test_install_listing(tmp_path, path, opening, closing, command):
    template = f"{opening}\n{command}\n{closing}\n"
    stale = template.format(operand=OPERAND, sdk=OPERAND)
    expected = template.format(operand=OPERAND, sdk="neo4j-agent-memory==0.9.1")
    if stale == expected:
        with pytest.raises(ValueError, match="Unsupported"):
            check_metadata(HEADERS + CURRENT + stale, "0.9.1", CURRENT + stale)
    else:
        with pytest.raises(ValueError, match="current install"):
            check_metadata(HEADERS + CURRENT + stale, "0.9.1", CURRENT + stale)
        assert pin_readme(stale, "0.9.1") == expected
        check_metadata(HEADERS + expected, "0.9.1", expected)

    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(stale.encode())
    changes = [path] if stale != expected else []
    assert update_pins(tmp_path, "0.9.1", check=True) == changes
    assert page.read_bytes() == stale.encode()
    assert update_pins(tmp_path, "0.9.1") == changes
    assert page.read_bytes() == expected.encode()
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")


@pytest.mark.parametrize("tutorial", ["first-agent-memory", "knowledge-graph"])
def test_tutorial_setup_versions(tmp_path, tutorial):
    root = Path(__file__).resolve().parents[2]
    path = f"docs/modules/ROOT/pages/tutorials/{tutorial}.adoc"
    text = (root / path).read_text()
    start = text.index("== 1. Install the lesson dependencies")
    section = text[start : text.index("=== Create and check the local files", start)]
    published = read_consumer_version(root)
    assert section.count(published) == 4
    # Use the complete shipped setup, with a fixed starting point in the copy only.
    before = section.replace(published, "0.8.0").replace("\n", "\r\n")
    expected = before.replace("0.8.0", "0.9.0")
    page = tmp_path / path
    page.parent.mkdir(parents=True)
    page.write_bytes(before.encode())

    assert update_pins(tmp_path, "0.9.0", check=True) == [path]
    assert page.read_bytes() == before.encode()
    assert update_pins(tmp_path, "0.9.0") == [path]
    assert page.read_bytes() == expected.encode()
    assert not update_pins(tmp_path, "0.9.0", check=True)
    assert not update_pins(tmp_path, "0.9.0")

    for site in (
        "assert version('neo4j-agent-memory') == '0.9.0'",
        "print('SDK 0.9.0 import verified')",
    ):
        assert expected.count(site) == 1
        stale = expected.replace(site, site.replace("0.9.0", "0.8.0"))
        page.write_bytes(stale.encode())
        assert update_pins(tmp_path, "0.9.0", check=True) == [path]
        assert page.read_bytes() == stale.encode()
        assert update_pins(tmp_path, "0.9.0") == [path]
        assert page.read_bytes() == expected.encode()


def test_protected_tutorial_lookalikes(tmp_path):
    page = tmp_path / "docs/modules/ROOT/pages/tutorials/demo.adoc"
    page.parent.mkdir(parents=True)
    message = "SDK 0.8.0 import verified"
    check = (
        'python -c "from importlib.metadata import version; import neo4j_agent_memory; '
        f"assert version('neo4j-agent-memory') == '0.8.0'; print('{message}')\""
    )
    source = (
        f"Previously `{message}`.\nAn unrelated `{message}` sentence.\n"
        f'message = "{message}"\n'
        f"[source,python]\n----\n{check}\nprint('{message}')\n----\n"
        f"[source,bash]\n----\n# {check}\necho {check}\n"
        f"python -c \"print('{message}')\"\nuvx tool {check}\n"
        f"log '{OPERAND}' 'Install Python 0.8.0'\n----\n"
        f"Example `log {OPERAND}`.\n"
        "uvx tool 'published Python 0.8.0 package'\n"
        "log 'published Python 0.8.0 package'\n"
        "# published Python 0.8.0 package\n"
    )
    page.write_bytes(source.encode())
    assert not update_pins(tmp_path, "0.9.0", check=True)
    assert not update_pins(tmp_path, "0.9.0")
    assert page.read_bytes() == source.encode()


@pytest.mark.parametrize(
    "command",
    [
        f"sudo pip install {OPERAND}",
        f"pip install --unsupported {OPERAND}",
        f"pip install --unsupported {OPERAND} # test",
        'pip install neo4j-agent-memory=="0.8".0',
        f'pip install "{OPERAND}',
        f"pip --target dir install {OPERAND}",
        f"pip install {OPERAND} --index-url",
        f"pip install --upgrade=yes {OPERAND}",
        f"uvx --from {OPERAND} --with=",
        f"uvx --python --with {OPERAND} tool",
        f"uvx --with={OPERAND} --unknown tool",
        f"python -Im pip install {OPERAND}",
        f"pip3 install {OPERAND}",
    ],
    ids=[
        "wrapper",
        "option",
        "commented-option",
        "nonliteral",
        "unclosed-quote",
        "install-only-option",
        "missing-index",
        "flag-equals",
        "empty-with",
        "missing-python",
        "unknown-after-with",
        "python-cluster",
        "pip3",
    ],
)
def test_unsupported_install_policies(tmp_path, command):
    source = CURRENT + f"Use `{command}`.\n"
    _, unsupported = _recognized_commands(source)
    assert unsupported.kind == "unsupported"
    assert unsupported.diagnostic
    assert unsupported.versions == ()
    with pytest.raises(ValueError, match="Unsupported|literal"):
        pin_readme(source, "0.9.1")
    with pytest.raises(ValueError, match="Unsupported|literal"):
        check_metadata(HEADERS + source, "0.9.1", source)
    page = tmp_path / "README.md"
    page.write_text(source)
    assert not update_pins(tmp_path, "0.9.1", check=True)
    assert not update_pins(tmp_path, "0.9.1")
    assert page.read_text() == source


def test_inline_comment_boundaries(tmp_path):
    template = (
        f"Use `pip install other # pip install {OPERAND}` "
        f"or `uvx tool --from {OPERAND} # test`.\r\n"
        f"Use `pip install neo4j-agent-memory=={{version}} # {OPERAND}` "
        f"and `uvx --from neo4j-agent-memory=={{version}} tool --with {OPERAND}`.\r\n"
    )
    stale = template.format(version="0.8.0")
    expected = template.format(version="0.9.1")
    assert pin_readme(stale, "0.9.1") == expected
    check_metadata(HEADERS + expected, "0.9.1", expected)

    page = tmp_path / "README.md"
    page.write_bytes(stale.encode())
    assert update_pins(tmp_path, "0.9.1") == ["README.md"]
    assert page.read_bytes() == expected.encode()
    assert not update_pins(tmp_path, "0.9.1", check=True)
