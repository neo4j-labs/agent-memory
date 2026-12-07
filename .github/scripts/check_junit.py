"""Checks one pytest run's JUnit XML so that a suite cannot pass CI by skipping.

pytest's exit code already fails a job on any failure or error. What it does not
catch is a suite whose tests skip: a backend that failed to load, a fixture that
skips when a service is missing, a module-level importorskip. This script reads
the JUnit file pytest wrote (`--junitxml`) and fails unless all of these hold:

- the file exists and parses, it holds at least one test, at least one passed, and
  none failed or errored (a collection error is an errored test case);
- every skipped test is covered by an `--allow SCOPE REASON` pair: REASON must match
  the whole skip reason (not a part of it), and the test must be in SCOPE, which is
  either `neo4j-tests` (a test of the Neo4j half, see below) or a regular expression
  that must match the whole test id (`classname::name`). An xfail is reported as a
  skip, so it fails too unless allowed;
- for each `--half CLASS` (`relate` or `neo4j`), at least one test of that half ran,
  and every test of it passed: no skip is accepted on a test of a half under test,
  whatever its reason;
- for each `--require-pass REGEX`, at least one test whose whole id matches REGEX
  passed: a named test must have run, not merely some test (the framework adapters'
  jobs name each documentation group that requires their adapter this way).

Which half a test belongs to comes from `--backends FILE`, which the pytest plugin
nam_ci_backends.py writes: `neo4j` when a parameter names Neo4j or the test requests
a fixture named after it, `relate` when a parameter names Relate and none names
Neo4j, `neutral` otherwise. `--neo4j-test REGEX` adds the tests whose whole id
matches to the Neo4j half: tests that use Neo4j but show it neither way (a test
comparing both backends, or one that probes Neo4j itself). A new such test makes
the Relate job fail until it is listed; that is deliberate: the job never guesses.

It uses only the standard library and prints a summary, which it also appends to the
job's step summary when GITHUB_STEP_SUMMARY is set. It is CI tooling: it changes
nothing in the library, the harness or the tests. test_check_junit.py checks it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

HALVES = ("relate", "neo4j")
NEO4J_SCOPE = "neo4j-tests"


def outcomes(path: str) -> list[tuple[str, str, str]]:
    """(test id, outcome, skip reason) for every test case in the file."""
    cases = []
    for case in ET.parse(path).getroot().iter("testcase"):
        test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None:
            outcome, reason = "failed", ""
        elif case.find("error") is not None:
            outcome, reason = "error", ""
        elif (skipped := case.find("skipped")) is not None:
            outcome, reason = "skipped", skipped.get("message") or (skipped.text or "").strip()
        else:
            outcome, reason = "passed", ""
        cases.append((test_id, outcome, reason))
    return cases


def check(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """The summary lines and the problems."""
    if not os.path.exists(args.junit):
        return [], [f"{args.junit} was not written (pytest did not run to the end)"]
    try:
        cases = outcomes(args.junit)
    except ET.ParseError as error:
        return [], [f"{args.junit} is not well-formed JUnit XML ({error})"]
    backends: dict[str, str] = {}
    problems: list[str] = []
    if args.backends:
        try:
            with open(args.backends, encoding="utf-8") as handle:
                backends = json.load(handle)
        except (OSError, ValueError) as error:
            problems.append(f"the backends file {args.backends} could not be read ({error})")
    elif args.half:
        problems.append("--half needs --backends (the nam_ci_backends plugin's file): halves cannot be told apart")
    if backends:
        unknown = [test_id for test_id, outcome, _ in cases if test_id not in backends and outcome != "error"]
        if unknown:  # the plugin did not see a test the report holds: its half cannot be known
            problems.append(f"{len(unknown)} tests are missing from the backends file, e.g. {unknown[0]}")
    extra_neo4j = [re.compile(pattern) for pattern in args.neo4j_test]

    def half(test_id: str) -> str:
        if any(pattern.fullmatch(test_id) for pattern in extra_neo4j):
            return "neo4j"
        return backends.get(test_id, "neutral")

    allowed = [(scope, re.compile(reason, re.DOTALL)) for scope, reason in args.allow]

    def covered(test_id: str, reason: str) -> bool:
        for scope, pattern in allowed:
            in_scope = half(test_id) == "neo4j" if scope == NEO4J_SCOPE else re.fullmatch(scope, test_id) is not None
            if in_scope and pattern.fullmatch(reason):
                return True
        return False

    counts = Counter(outcome for _, outcome, _ in cases)
    if not cases:
        problems.append("the file holds no test")
    if counts["failed"] or counts["error"]:
        problems.append(f"{counts['failed']} failed and {counts['error']} errors")
    if cases and not counts["passed"]:
        problems.append("no test passed")
    uncovered: Counter = Counter()
    for test_id, outcome, reason in cases:
        if outcome == "skipped" and not covered(test_id, reason):
            uncovered[reason] += 1
            if uncovered[reason] == 1:
                problems.append(f"{test_id} skipped for a reason this job does not accept for it: {reason!r}")
    for reason, n in uncovered.items():
        if n > 1:
            problems.append(f"... and {n - 1} more skipped with that reason: {reason[:120]!r}")
    for pattern in args.require_pass:
        if not any(outcome == "passed" and re.fullmatch(pattern, test_id) for test_id, outcome, _ in cases):
            problems.append(f"no test matching {pattern!r} passed")
    for name in args.half:
        members = [(test_id, outcome) for test_id, outcome, _ in cases if half(test_id) == name]
        if not members:
            problems.append(f"no test of the {name} half ran")
        elif any(outcome != "passed" for _, outcome in members):
            not_passed = [test_id for test_id, outcome in members if outcome != "passed"]
            problems.append(f"{len(not_passed)} of the {len(members)} tests of the {name} half did not pass, "
                            f"e.g. {not_passed[0]}")

    reasons = Counter(reason for _, outcome, reason in cases if outcome == "skipped")
    lines = [f"### {args.suite}", "",
             f"{len(cases)} tests: {counts['passed']} passed, {counts['skipped']} skipped, "
             f"{counts['failed']} failed, {counts['error']} errors", ""]
    lines += [f"- skipped {n}: {reason}" for reason, n in sorted(reasons.items())]
    for name in args.half:
        members = sum(1 for test_id, _, _ in cases if half(test_id) == name)
        lines.append(f"- {name} half: {members} tests, every one required to pass")
    for pattern in args.require_pass:
        passed = sum(1 for test_id, outcome, _ in cases if outcome == "passed" and re.fullmatch(pattern, test_id))
        lines.append(f"- required to pass: {pattern} ({passed} passed)")
    return lines, problems


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("junit", help="the JUnit XML file pytest wrote")
    p.add_argument("--suite", required=True, help="a name for the summary")
    p.add_argument("--backends", help="the JSON file the nam_ci_backends plugin wrote")
    p.add_argument("--allow", nargs=2, action="append", default=[], metavar=("SCOPE", "REASON"),
                   help=f"accept a skip whose whole reason matches REASON on a test in SCOPE ('{NEO4J_SCOPE}', "
                        "or a regex matching the whole test id); repeatable")
    p.add_argument("--half", action="append", default=[], choices=HALVES,
                   help="every test of this half must pass, and at least one must exist; repeatable")
    p.add_argument("--require-pass", action="append", default=[], metavar="REGEX",
                   help="at least one test whose whole id matches must have passed; repeatable")
    p.add_argument("--neo4j-test", action="append", default=[], metavar="REGEX",
                   help="tests whose whole id matches belong to the Neo4j half; repeatable")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    lines, problems = check(args)
    lines += [""] + [f"**FAILED:** {problem}" for problem in problems] + ([] if problems else ["Result check: OK"])
    print("\n".join(lines))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n\n")
    for problem in problems:
        print(f"::error::{args.suite}: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
