"""Run the conformance kit's Bronze, Silver and Gold tests over the Memory in kit_plugin.py,
then read the kit's compliance report."""

import contextlib
import io
import json

import pytest
from tck.report.compliance_report import generate_report

# tag::run[]
arguments = [
    "--pyargs", "tck.tests.v1",          # the kit's own tests, as installed
    "-m", "bronze or silver or gold",    # Platinum covers a hosted service's operations
    "--noconftest", "-p", "kit_plugin",  # our fixtures, not the kit's reference adapter
    "-p", "no:cacheprovider", "--rootdir", ".",
    "-o", "asyncio_mode=auto",
    "-o", "asyncio_default_fixture_loop_scope=session",
    "-o", "asyncio_default_test_loop_scope=session",
    "--json-report", "--json-report-file=results.json",
]
log = io.StringIO()
with contextlib.redirect_stdout(log):  # pytest's own progress output, kept out of the way
    exit_code = pytest.main(arguments)
# end::run[]

# tag::report[]
report = generate_report("results.json", implementation_name="neo4j-agent-memory")
with open("compliance_report.json", "w") as out:
    json.dump(report, out, indent=2)

print("tier achieved:", report["tier_achieved"])
for tier, result in report["tiers"].items():
    print(f"  {tier}: {result['status']}, {result['passed']} of {result['total']} passed, "
          f"{result['failed']} failed, {result['skipped']} skipped")
for test in report["tests"]:
    if test["outcome"] != "passed":
        print("  not passed:", test["nodeid"], test["outcome"])
# end::report[]
if exit_code != 0:
    print(log.getvalue())
raise SystemExit(exit_code)
