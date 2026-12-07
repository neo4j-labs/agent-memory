"""scripts/report_footprint.py measures what it says it does."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_footprint.py"


def load():
    spec = importlib.util.spec_from_file_location("report_footprint", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_it_counts_source_lines_and_the_environment():
    report = load()
    lines, files = report.source_lines()
    assert files >= 20 and lines > 1_000  # reported, with no cap (ADR 0073)
    assert not hasattr(report, "BUDGET_LINES")
    size, site = report.installed_size_mb()
    assert size > 10 and site.is_dir()


def test_cold_import_times_a_fresh_interpreter_and_reports_failure():
    report = load()
    report.REPEATS = 2
    assert report.cold_import_ms("import json") > 0
    assert report.cold_import_ms("import no_such_module_anywhere") is None
