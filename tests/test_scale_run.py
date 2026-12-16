"""Exercise the scale command on a disposable store, without enforcing smoke timings."""

import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from support.neo4j_target import checked_neo4j_uri

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
OPERATIONS = (
    "runs.stats", "runs.daily", "runs.tool_usage", "runs.tool_gaps", "runs.unmet_criteria", "runs.list",
    "skills.list", "run_sets.list", "review.pending.entity_pair", "review.pending.promotion", "review.counts",
    "review.decide", "flush", "curation", "slices.export", "slices.apply", "delete_message",
    "forget.conversation", "forget.user", "counts", "wipe",
)


@pytest.mark.parametrize("backend", ["relate", "neo4j"])
def test_scale_run(backend, tmp_path):
    if backend == "neo4j":
        checked_neo4j_uri()
    path = tmp_path / "smoke.json"
    subprocess.run([sys.executable, str(SCRIPTS / "scale_run.py"), "--engine", backend,
                    "--size", "smoke", "--output", str(path)], check=True)
    result = json.loads(path.read_text())
    assert result["engine"] == backend and result["size"] == "smoke" and not result["overruns"]
    assert all(result[field] for field in ("engine_version", "runner", "python", "date", "commit", "seed_seconds"))
    sizes = result["sizes"]
    assert (sizes["runs"], sizes["messages"], sizes["statements"], sizes["vector_width"]) == (50, 500, 120, 1536)
    operations = result["operations"]
    assert tuple(operations) == OPERATIONS
    for op in operations.values():
        assert op["seconds"] > 0 and op["statements"] > 0 and op["rows"] >= 0
    export = operations["slices.export"]
    assert export["bytes"] > 0 and export["peak_bytes"] > 0
    assert operations["slices.apply"]["success"]


def test_full_run_fails_after_reporting_every_operation(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import scale_run

    budgets = tomllib.loads((SCRIPTS / "scale_budgets.toml").read_text())
    assert set(budgets) == {*OPERATIONS, "export_peak_ratio"}
    assert all(set(limits) == {"relate", "neo4j"} and min(limits.values()) > 0 for limits in budgets.values())

    async def slow_daily(backend, size, directory):
        assert size == "full"
        operations = {key: dict(seconds=0.001, statements=2, rows=1) for key in OPERATIONS}
        operations["runs.daily"]["seconds"] = budgets["runs.daily"][backend] + 1
        operations["slices.export"].update(peak_bytes=199, bytes=100)
        return dict(operations=operations)

    monkeypatch.setattr(scale_run, "run_workload", slow_daily)
    path = tmp_path / "overrun.json"
    assert scale_run.main(["--engine", "relate", "--size", "full", "--output", str(path)]) == 1
    report = json.loads(path.read_text())
    assert tuple(report["operations"]) == OPERATIONS
    [miss] = report["overruns"]
    output = capsys.readouterr()
    assert "runs.daily" in miss and miss in output.err
    assert [line.split()[0] for line in output.out.splitlines()] == list(OPERATIONS)


def test_neo4j_requires_explicit_disposable_target(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NAM_TEST_NEO4J_URI", raising=False)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import scale_run

    with pytest.raises(SystemExit) as failure:
        scale_run.main(["--engine", "neo4j", "--size", "smoke", "--output", str(tmp_path / "refused")])
    assert failure.value.code and "NAM_TEST_NEO4J_URI" in capsys.readouterr().err
