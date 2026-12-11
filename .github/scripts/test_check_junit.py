"""Self-check of check_junit.py on made-up JUnit files, so that the guard cannot rot unnoticed.

run_suite.sh runs it before every suite (`python3 -m unittest discover -s .github/scripts
-p test_check_junit.py`); it takes well under a second and needs only the standard library.
The reasons and test ids follow the real ones run_suite.sh accepts.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock
from xml.sax.saxutils import quoteattr

import check_junit

UNREACHABLE = ("Neo4j at bolt://127.0.0.1:1 is unreachable (ServiceUnavailable: Couldn't connect to 127.0.0.1:1 "
               "(resolved to ('127.0.0.1:1',)):\nFailed to establish connection to ResolvedIPv4Address(('127.0.0.1', 1)) "
               "(reason [Errno 111] Connection refused)); start it with `docker start nam-neo4j`")
UNREACHABLE_PATTERN = (r"Neo4j at bolt://127\.0\.0\.1:1 is unreachable \(ServiceUnavailable: Couldn't connect to "
                       r"127\.0\.0\.1:1 \(resolved to .*\(reason \[Errno [0-9]+\] Connection refused\)\); start it with "
                       r"`docker start nam-neo4j`")
RELATE_MODE = ["--half", "relate", "--allow", "neo4j-tests", UNREACHABLE_PATTERN]


def case(test_id: str, outcome: str = "passed", reason: str = "") -> str:
    classname, name = test_id.split("::")
    body = {"passed": "",
            "skipped": f"<skipped type=\"pytest.skip\" message={quoteattr(reason)}/>",
            "xfail": f"<skipped type=\"pytest.xfail\" message={quoteattr(reason)}/>",
            "failed": "<failure message=\"assert False\">assert False</failure>",
            "error": "<error message=\"collection failure\">ImportError: no module</error>"}[outcome]
    return f"<testcase classname={quoteattr(classname)} name={quoteattr(name)} time=\"0.01\">{body}</testcase>"


def junit(*cases: str) -> str:
    return ("<?xml version=\"1.0\" encoding=\"utf-8\"?><testsuites><testsuite name=\"pytest\">"
            + "".join(cases) + "</testsuite></testsuites>")


# A small suite shaped like the library's: a test on each backend, a Neo4j-only test (fixture).
BACKENDS = {"tests.test_a::test_x[neo4j]": "neo4j", "tests.test_a::test_x[relate]": "relate",
            "tests.test_a::test_y[neo4j]": "neo4j", "tests.test_a::test_y[relate]": "relate",
            "tests.test_a::test_z[relate]": "relate", "tests.test_b::test_on_neo4j_only": "neo4j",
            "tests.test_b::test_plain": "neutral", "tests.test_c::test_both_backends": "neutral",
            "tests.test_c::test_relate_to_neo4j[relate-to-neo4j]": "neo4j"}
GREEN = [case("tests.test_a::test_x[neo4j]", "skipped", UNREACHABLE), case("tests.test_a::test_x[relate]"),
         case("tests.test_a::test_y[neo4j]", "skipped", UNREACHABLE), case("tests.test_a::test_y[relate]"),
         case("tests.test_a::test_z[relate]"), case("tests.test_b::test_on_neo4j_only", "skipped", UNREACHABLE),
         case("tests.test_b::test_plain"), case("tests.test_c::test_relate_to_neo4j[relate-to-neo4j]", "skipped", UNREACHABLE)]


class CheckJunit(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        environ = mock.patch.dict(os.environ)  # the made-up runs stay out of the job's step summary
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("GITHUB_STEP_SUMMARY", None)
        self.junit = os.path.join(self.dir.name, "junit.xml")
        self.backends = os.path.join(self.dir.name, "backends.json")
        with open(self.backends, "w", encoding="utf-8") as handle:
            json.dump(BACKENDS, handle)

    def run_check(self, xml: str | None, *options: str, backends: bool = True) -> tuple[int, str]:
        if xml is not None:
            with open(self.junit, "w", encoding="utf-8") as handle:
                handle.write(xml)
        argv = [self.junit, "--suite", "self-check", *(["--backends", self.backends] if backends else []), *options]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check_junit.main(argv)
        return code, out.getvalue()

    def assert_red(self, xml: str | None, *options: str, expect: str, **kw) -> None:
        code, out = self.run_check(xml, *options, **kw)
        self.assertEqual(code, 1, out)
        self.assertIn(expect, out)

    def assert_green(self, xml: str, *options: str, **kw) -> None:
        code, out = self.run_check(xml, *options, **kw)
        self.assertEqual(code, 0, out)
        self.assertIn("Result check: OK", out)

    # --- what a Relate run accepts ------------------------------------------------------------

    def test_a_relate_run_with_only_the_neo4j_half_skipped_is_green(self):
        self.assert_green(junit(*GREEN), *RELATE_MODE)

    def test_the_reviewers_first_case_a_reason_that_only_contains_the_allowed_one(self):
        forged = "BROKEN: relate backend failed. " + UNREACHABLE
        xml = junit(*GREEN[:-1], case("tests.test_a::test_z[relate]", "skipped", forged))
        self.assert_red(xml, *RELATE_MODE, expect="does not accept")
        on_neo4j = junit(case("tests.test_a::test_x[relate]"), case("tests.test_a::test_x[neo4j]", "skipped", forged))
        self.assert_red(on_neo4j, *RELATE_MODE, expect="does not accept")  # in full, even on a Neo4j test

    def test_the_reviewers_second_case_all_but_one_relate_test_skipped(self):
        xml = junit(case("tests.test_a::test_x[relate]"), case("tests.test_a::test_y[relate]", "skipped", UNREACHABLE),
                    case("tests.test_a::test_z[relate]", "skipped", UNREACHABLE))
        self.assert_red(xml, *RELATE_MODE, expect="2 of the 3 tests of the relate half did not pass")

    def test_a_relate_test_skipped_with_the_exact_allowed_reason_is_red(self):
        xml = junit(*[c for c in GREEN if "test_z[relate]" not in c],
                    case("tests.test_a::test_z[relate]", "skipped", UNREACHABLE))
        self.assert_red(xml, *RELATE_MODE, expect="tests.test_a::test_z[relate] skipped")

    def test_a_neutral_test_cannot_take_the_neo4j_skip_unless_listed(self):
        xml = junit(*GREEN, case("tests.test_c::test_both_backends", "skipped", UNREACHABLE))
        self.assert_red(xml, *RELATE_MODE, expect="tests.test_c::test_both_backends skipped")
        self.assert_green(xml, *RELATE_MODE, "--neo4j-test", r"tests\.test_c::test_both_backends")

    def test_a_scoped_allowance_holds_only_on_its_tests(self):
        allow = ["--allow", r"tests\.test_cognee::test_real_cognee_end_to_end", "needs EXAMPLE_COGNEE_E2E=1 and uv"]
        right = junit(case("tests.test_store::test_ok"),
                      case("tests.test_cognee::test_real_cognee_end_to_end", "skipped", "needs EXAMPLE_COGNEE_E2E=1 and uv"))
        wrong = junit(case("tests.test_store::test_ok"),
                      case("tests.test_store::test_other", "skipped", "needs EXAMPLE_COGNEE_E2E=1 and uv"))
        self.assert_green(right, *allow, backends=False)
        self.assert_red(wrong, *allow, expect="tests.test_store::test_other skipped", backends=False)

    def test_an_unlisted_skip_is_red(self):
        xml = junit(case("tests.test_store::test_ok"), case("tests.test_store::test_other", "skipped", "no relate-db"))
        self.assert_red(xml, expect="does not accept", backends=False)

    # --- what a Neo4j run requires --------------------------------------------------------------

    def test_a_neo4j_run_needs_both_halves_to_pass(self):
        passed = [case(test_id) for test_id in BACKENDS]
        self.assert_green(junit(*passed), "--half", "relate", "--half", "neo4j")
        self.assert_red(junit(*GREEN), "--half", "relate", "--half", "neo4j", expect="of the neo4j half did not pass")

    def test_a_half_with_no_test_is_red(self):
        xml = junit(case("tests.test_a::test_x[relate]"))
        self.assert_red(xml, "--half", "relate", "--half", "neo4j", expect="no test of the neo4j half ran")

    def test_a_half_without_the_backends_file_is_red(self):
        self.assert_red(junit(*GREEN), *RELATE_MODE, expect="--half needs --backends", backends=False)

    def test_a_test_the_plugin_did_not_record_is_red(self):
        xml = junit(*GREEN, case("tests.test_new::test_unseen"))
        self.assert_red(xml, *RELATE_MODE, expect="missing from the backends file")

    # --- what was red before and must stay red ---------------------------------------------------

    def test_no_file_is_red(self):
        self.assert_red(None, expect="was not written", backends=False)

    def test_a_truncated_file_is_red(self):
        self.assert_red(junit(*GREEN)[:150], expect="not well-formed", backends=False)

    def test_a_collection_error_is_red(self):
        self.assert_red(junit(case("tests.test_a::test_x[relate]"), case("::tests.test_broken", "error")),
                        expect="1 errors", backends=False)

    def test_a_failure_is_red(self):
        self.assert_red(junit(case("tests.test_a::test_x[relate]"), case("tests.test_a::test_y[relate]", "failed")),
                        expect="1 failed", backends=False)

    def test_zero_tests_is_red(self):
        self.assert_red(junit(), expect="holds no test", backends=False)

    def test_nothing_passed_is_red(self):
        xml = junit(case("tests.test_b::test_on_neo4j_only", "skipped", UNREACHABLE))
        self.assert_red(xml, "--allow", "neo4j-tests", UNREACHABLE_PATTERN, expect="no test passed")

    # --- a named test must have passed (the adapters' documentation groups) ------------------

    DOCS = "tests.test_docs_examples::test_example_group_with_requires_runs_and_prints_what_the_pages_show"
    OWN = r"tests\.test_docs_examples::test_example_group_with_requires_runs_and_prints_what_the_pages_show\[(?:langchain\-models_openai|langchain\-models_ollama)\]"
    OTHER = "needs neo4j_agent_memory_pydantic_ai, which this environment cannot import"
    SCOPE = r"tests\.test_docs_examples::test_example_group_with_requires_runs_and_prints_what_the_pages_show\[[^]]+\]"

    def test_the_adapters_own_group_passing_is_green(self):
        self.assert_green(junit(case(f"{self.DOCS}[langchain-models_openai]"),
                                case(f"{self.DOCS}[pydantic-ai-models_openai]", "skipped", self.OTHER)),
                          "--allow", self.SCOPE, self.OTHER, "--require-pass", self.OWN, backends=False)

    def test_a_placeholder_passing_in_place_of_the_adapters_group_is_red(self):
        self.assert_red(junit(case(f"{self.DOCS}[none]")), "--require-pass", self.OWN,
                        expect="no test matching", backends=False)

    def test_another_group_passing_while_the_adapters_own_skips_is_red(self):
        self.assert_red(junit(case(f"{self.DOCS}[langchain-models_openai]", "skipped", self.OTHER),
                              case(f"{self.DOCS}[pydantic-ai-models_openai]")),
                        "--allow", self.SCOPE, self.OTHER, "--require-pass", self.OWN,
                        expect="no test matching", backends=False)

    def test_a_required_pattern_must_match_the_whole_id(self):
        self.assert_red(junit(case(f"{self.DOCS}[langchain-models_openai-extra]")), "--require-pass", self.OWN,
                        expect="no test matching", backends=False)

    def test_an_xfail_is_red(self):
        xml = junit(case("tests.test_store::test_ok"), case("tests.test_store::test_known", "xfail", "known bug"))
        self.assert_red(xml, expect="does not accept", backends=False)


if __name__ == "__main__":
    unittest.main()
