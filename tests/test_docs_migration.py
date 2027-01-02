"""Check migration links, adapter guidance and the table of environment variables."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "neo4j_agent_memory"
GUIDE = ROOT / "docs" / "modules" / "ROOT" / "pages" / "how-to" / "migrate-from-0-8.adoc"
AGENTCORE_STATUS = (
    "AgentCore has no adapter in 1.0. A rebuild after 1.0 depends on demand "
    "and has no committed release date."
)


def test_unreleased_links_to_migration_sections():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    _, heading, rest = changelog.partition("\n## [Unreleased]\n")
    assert heading
    unreleased = rest.partition("\n## ")[0]
    targets = set(re.findall(r"\[[^\]]+\]\(([^)]+)\)", unreleased))
    guide = GUIDE.relative_to(ROOT).as_posix()
    page = GUIDE.read_text(encoding="utf-8").splitlines()
    for section in ("api", "data", "configuration", "missing-features", "integrations"):
        assert f"{guide}#{section}" in targets
        assert f"[#{section}]" in page

    breaking = unreleased.split("### Breaking changes from 0.8\n")[1].partition("\n### ")[0]
    [agentcore] = [item for item in breaking.split("\n- ") if "AgentCore" in item]
    link, *status, request = agentcore.strip().splitlines()
    assert "AWS Bedrock AgentCore" in link and f"({guide}#integrations)" in link
    assert " ".join(line.strip() for line in status) == AGENTCORE_STATUS
    assert "https://github.com/neo4j-labs/agent-memory/issues/new" in request


def test_agentcore_has_its_own_migration_guidance():
    table = GUIDE.read_text(encoding="utf-8").split("[#integrations]")[1].split("|===")[1]
    rows = table.strip().split("\n\n")
    [six] = [row for row in rows if "`crewai`" in row]
    assert set(re.findall(r"`(\w+)`", six.splitlines()[0])) == {
        "crewai", "google_adk", "llamaindex", "microsoft_agent", "openai_agents", "strands"
    }
    [agentcore] = [row for row in rows if "agentcore" in row.lower()]
    label, guidance = agentcore.split("\n|")
    assert label == "|AWS Bedrock AgentCore (`agentcore`)"
    status, tools, request = guidance.splitlines()
    assert status == AGENTCORE_STATUS
    assert "xref:how-to/memory-tools.adoc[" in tools and "`neo4j_agent_memory.tools`" in tools
    assert "https://github.com/neo4j-labs/agent-memory/issues/new[" in request
    assert "concrete use case" in request


def _environment_reads(package: Path) -> set[str]:
    names = set()
    files = [package] if package.is_file() else package.rglob("*.py")
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in {
                "os.getenv", "getenv", "os.environ.get", "environ.get"
            }:
                key = node.args[0] if node.args else next(kw.value for kw in node.keywords if kw.arg == "key")
            elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                  and ast.unparse(node.value) in {"os.environ", "environ"}):
                key = node.slice
            else:
                continue
            assert isinstance(key, ast.Constant) and isinstance(key.value, str), (
                f"{path}:{node.lineno}: cannot check a dynamic environment variable name"
            )
            names.add(key.value)
    return names


@pytest.fixture(scope="module")
def package_names() -> set[str]:
    return _environment_reads(PACKAGE)


def _environment_table(page: str) -> str:
    start = "// tag::environment-variables[]"
    end = "// end::environment-variables[]"
    assert page.count(start) == page.count(end) == 1
    tagged = page.split(start)[1].split(end)[0]
    _, table, _ = tagged.split("|===")
    return table


def _check_table(names: set[str], page: str) -> None:
    table = _environment_table(page)
    documented = set(re.findall(r"`([A-Z_][A-Z0-9_]*)`", table))
    assert documented == names


def test_http_remote_has_no_environment_defaults():
    # A new read of a hosted client's key would leave the package-wide set unchanged.
    assert not _environment_reads(PACKAGE / "http_remote.py")
    table = _environment_table(GUIDE.read_text(encoding="utf-8"))
    [client] = [row for row in table.strip().split("\n\n") if "`HttpRemote`" in row]
    label, settings = client.split("\n|")
    assert "`sync`" in label
    assert settings.startswith("None.") and "`endpoint`" in settings and "`api_key`" in settings


def test_migration_table_matches_package(package_names):
    _check_table(package_names, GUIDE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("read", [
    'os.getenv("EXTRA")', 'os.environ.get("EXTRA", "")', 'os.environ["EXTRA"]',
])
def test_undocumented_read_fails(tmp_path, read, package_names):
    (tmp_path / "extra.py").write_text(f"import os\nvalue = {read}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="EXTRA"):
        _check_table(package_names | _environment_reads(tmp_path), GUIDE.read_text(encoding="utf-8"))


def test_obsolete_table_entry_fails(package_names):
    page = GUIDE.read_text(encoding="utf-8").replace("`NEO4J_PASSWORD`", "`NEO4J_PASSWORD` and `OBSOLETE`")
    with pytest.raises(AssertionError, match="OBSOLETE"):
        _check_table(package_names, page)


def test_legacy_prose_outside_the_table_is_ignored(package_names):
    page = GUIDE.read_text(encoding="utf-8")
    _check_table(package_names, "`NAM_LEGACY`\n" + page + "\n`MEMORY_WORKSPACE_ID`")
