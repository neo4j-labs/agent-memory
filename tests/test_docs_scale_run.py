"""Keep the published costs reproducible from the two saved full reports."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "docs/modules/ROOT"
REPORTS = MODULE / "partials/generated/scale-run.json"


@pytest.fixture
def scale_run(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import scale_run

    return scale_run


def test_published_measurements(scale_run, tmp_path):
    output = tmp_path / "scale-run.adoc"
    assert scale_run.main(["--render", str(REPORTS), "--output", str(output)]) == 0
    assert output.read_bytes() == REPORTS.with_suffix(".adoc").read_bytes()
    page = (MODULE / "pages/how-to/many-users.adoc").read_text()
    assert "include::partial$generated/scale-run.adoc[]" in page.split("[#measured-costs]")[1]

    reports = json.loads(REPORTS.read_text())
    assert set(reports) == {"relate", "neo4j"}
    table = output.read_text()
    assert "|Relate (s) |Queries |Rows |Neo4j (s) |Queries |Rows" in table
    rows = {}
    for line in table.splitlines():
        if line.startswith("|`"):
            name, *values = line[1:].split(" |")
            rows[name] = values
    for engine, start in (("relate", 0), ("neo4j", 3)):
        report = reports[engine]
        assert report["engine"] == engine and report["size"] == "full"
        assert report["sizes"]["statements"] >= 10_000
        assert all(f"{count:,}" in table for count in report["sizes"].values())
        assert report["date"] and report["date"][:10] in table
        for field in ("commit", "engine_version", "runner", "python"):
            assert report[field] and report[field] in table
        assert len(rows) == len(report["operations"])
        for name, op in report["operations"].items():
            assert rows[f"`{name}`"][start:start + 3] == [
                f"{op['seconds']:.4f}", f"{op['statements']:,}", f"{op['rows']:,}"]
        export = report["operations"]["slices.export"]
        assert 0 < export["peak_bytes"] < 2 * export["bytes"]
        assert all(f"{export[key]:,}" in table for key in ("bytes", "peak_bytes", "nodes"))


def test_cannot_publish_incomplete_measurements(scale_run):
    reports = json.loads(REPORTS.read_text())
    with pytest.raises(ValueError, match="Neo4j"):
        scale_run.render({"relate": reports["relate"]})
    del reports["neo4j"]["operations"]["runs.daily"]
    with pytest.raises(ValueError, match=r"neo4j.*runs\.daily"):
        scale_run.render(reports)
