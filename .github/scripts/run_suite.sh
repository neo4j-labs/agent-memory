#!/usr/bin/env bash
# Runs one test suite the way CI runs it, then checks its result (check_junit.py).
#
#   .github/scripts/run_suite.sh SUITE MODE
#
# SUITE: library | tck | langchain | pydantic-ai | examples
#   examples runs the notebooks in examples/ (tests/test_examples.py) on the stand-in models:
#   the test removes every model key from each notebook's kernel.
# MODE:
#   relate  Embedded Relate only. NAM_TEST_NEO4J_URI is forced to an address nothing
#           listens on (bolt://127.0.0.1:1), so the Neo4j half of a suite skips by design
#           and no database is touched. A skip is accepted only where it is listed below:
#           its whole reason must match, on the tests named for it (for the Neo4j skip,
#           tests of the Neo4j half only). Every test of the Relate half must pass.
#   neo4j   Neo4j with GDS as well (run for library, tck, langchain, pydantic-ai and
#           examples). NAM_TEST_NEO4J_URI and NAM_TEST_NEO4J_PASSWORD must name a
#           disposable database that may be WIPED. There is no default URI.
#           NAM_TEST_REQUIRE_NEO4J=1 makes an unreachable server fail. No skip is
#           accepted (except the library's one test of Python 3.12 behaviour, below 3.12,
#           and the documentation examples delegated to another job, below), and every test
#           of both halves must pass. Never run two suites against one database at the
#           same time.
#
# Documentation examples that import an adapter (a group with `requires`, docs/README.md) skip
# in the library suite, with one exact reason per adapter, accepted below in both modes. The
# langchain and pydantic-ai suites then run the documentation's test of those groups a second
# time, in the adapter's environment, with its own result check: every group whose `requires`
# names the adapter's module must have a passing case (the job fails when there is none), and
# only the other adapter's skip is accepted. The Relate TCK job likewise requires a pass of
# the conformance kit shell test, whose exact skip the library accepts in both modes.
#
# check_junit.py makes the check; test_check_junit.py, which runs first, checks it.
# nam_ci_backends.py, a pytest plugin, records which half each test belongs to.
# Library jobs can set NAM_CI_SHARD_INDEX and NAM_CI_SHARD_COUNT (both one-based).
# Each shard keeps the same JUnit checks and writes its reports under library-MODE-shard-INDEX.
# NAM_COVERAGE=1 measures the library on 3.13. Shards save data for the combined XML report.
#
# Every model endpoint points at a closed local port and no key is real.
# Python is whatever UV_PYTHON names. Dependencies come from each
# project's uv.lock with `uv sync --locked`, which fails when a lock is stale.
set -euo pipefail

suite=${1:?usage: run_suite.sh SUITE MODE}
mode=${2:?usage: run_suite.sh SUITE MODE}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export OPENAI_API_KEY=stub-not-a-key OPENAI_BASE_URL=http://127.0.0.1:18765/v1
export AZURE_OPENAI_API_KEY=stub-not-a-key AZURE_OPENAI_ENDPOINT=http://127.0.0.1:18765
unset PYTHONPATH NAM_TEST_TCK_DOCS

# The skip reasons a Relate run accepts, matched in full (re.DOTALL).
neo4j_unreachable='Neo4j at bolt://127\.0\.0\.1:1 is unreachable \(ServiceUnavailable: Couldn'"'"'t connect to 127\.0\.0\.1:1 \(resolved to .*\(reason \[Errno [0-9]+\] Connection refused\)\)\. Check NAM_TEST_NEO4J_URI'
# The documentation's test of the groups with `requires`, and the skip reason of a group needing
# each adapter (tests/test_docs_examples.py, requires_reason), matched in full.
docs_test='test_example_group_with_requires_runs_and_prints_what_the_pages_show'
docs_scope="tests\.test_docs_examples::$docs_test\[[^]]+\]"
tck_docs_test='test_conformance_kit_shell_snippets'
tck_docs_scope="tests\.test_docs_examples::$tck_docs_test"
docs_needs_pydantic_ai='needs neo4j_agent_memory_pydantic_ai, which this environment cannot import'
docs_needs_langchain='needs neo4j_agent_memory_langchain, which this environment cannot import'

# halves: the check_junit.py arguments on the backend halves, for the suites that have them.
case $mode in
  relate)
    export NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1
    unset NAM_TEST_NEO4J_PASSWORD NAM_TEST_REQUIRE_NEO4J
    halves=(--half relate --allow neo4j-tests "$neo4j_unreachable")
    ;;
  neo4j)
    : "${NAM_TEST_NEO4J_URI:?neo4j mode: set NAM_TEST_NEO4J_URI to a Neo4j database that may be wiped}"
    : "${NAM_TEST_NEO4J_PASSWORD:?neo4j mode: set NAM_TEST_NEO4J_PASSWORD}"
    export NAM_TEST_REQUIRE_NEO4J=1
    halves=(--half relate --half neo4j)
    ;;
  *) echo "unknown mode: $mode (relate or neo4j)" >&2; exit 2 ;;
esac

sync=()
args=()
check=()
# A suite's second run, of one test of the documentation's examples: docs_test_id names the test
# (empty: no second run), docs_name its result check, docs_env its extra environment, docs_check
# its check_junit.py arguments. With docs_module, every group that requires it must also pass.
docs_test_id='' docs_name='' docs_module=''
docs_env=()
docs_check=()
case $suite in
  library)
    dir=. sync=(--extra relate --extra tck --extra nams --extra server) args=(-p no:cacheprovider tests --ignore=tests/test_examples.py)
    # Tests of the Neo4j half that neither a parameter nor a fixture shows as such: they
    # compare the two backends, or probe Neo4j themselves. A new one fails the Relate job
    # (its skip is not accepted) until it is added here.
    for test in test_graph_legs::test_same_context_on_both_backends \
                test_query_conformance::test_every_deterministic_read_returns_the_same_on_both_engines \
                test_salience_paths::test_salience_same_on_both_backends \
                test_salience_paths::test_paths_same_on_both_backends \
                test_stores::test_bad_credentials_fail_instead_of_skipping \
                test_import_discipline::test_the_gds_values_on_neo4j_never_import_the_client \
                test_sync_memory::test_asyncio_run_per_call_is_what_the_facade_avoids \
                test_sync_memory::test_neo4j_driver_stays_on_one_loop; do
      check+=(--neo4j-test "tests\.$test")
    done
    check+=("${halves[@]}")
    # These documentation tests run separately in their own jobs.
    check+=(--allow "$tck_docs_scope" 'runs in the Relate TCK job')
    check+=(--allow "$docs_scope" "$docs_needs_pydantic_ai" --allow "$docs_scope" "$docs_needs_langchain")
    ;;
  examples)
    # The notebooks in examples/ on the stand-in models (tests/test_examples.py): the test removes the
    # stub keys from each kernel's environment, so no notebook takes its OpenAI branch.
    dir=. sync=(--group examples --extra relate --extra nams --extra server) args=(-p no:cacheprovider tests/test_examples.py)
    check+=("${halves[@]}")
    ;;
  tck)
    # The kit's own Bronze, Silver and Gold tests (conformance/README.md); 11 Platinum deselected.
    dir=. sync=(--extra relate --extra tck) args=(-c conformance/pytest.ini "--nam-backend=$mode")
    if [[ $mode == relate ]]; then
      # The two commands that run the full conformance kit belong to this job alone.
      docs_test_id=$tck_docs_test docs_name='TCK documentation examples'
      docs_env=(NAM_TEST_TCK_DOCS=1)
      docs_check=(--require-pass "$tck_docs_scope")
    fi
    ;;
  langchain|pydantic-ai)
    dir=integrations/$suite args=(-p no:cacheprovider tests)
    check+=("${halves[@]}")
    # The second run, of the documentation's groups: the other adapter's groups skip here.
    if [[ $suite == langchain ]]; then docs_other=$docs_needs_pydantic_ai; else docs_other=$docs_needs_langchain; fi
    docs_test_id=$docs_test docs_name="$suite documentation examples"
    docs_module=neo4j_agent_memory_${suite//-/_}
    docs_check=(--allow "$docs_scope" "$docs_other")
    ;;
  *) echo "unknown suite: $suite" >&2; exit 2 ;;
esac

out="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
if [[ -n ${NAM_CI_SHARD_INDEX+x}${NAM_CI_SHARD_COUNT+x} ]]; then
  if [[ $suite != library ]]; then
    echo 'NAM_CI_SHARD_INDEX and NAM_CI_SHARD_COUNT are only for the library suite' >&2
    exit 2
  fi
  # Check the index before using it in a directory name. Pytest validates the selection.
  if [[ ! ${NAM_CI_SHARD_INDEX:-} =~ ^[1-9][0-9]*$ || -z ${NAM_CI_SHARD_COUNT:-} ]]; then
    echo 'Set NAM_CI_SHARD_INDEX to a positive integer and supply NAM_CI_SHARD_COUNT' >&2
    exit 2
  fi
  out="$out/library-$mode-shard-$NAM_CI_SHARD_INDEX"
  mkdir -p "$out"
  manifest="$out/library-$mode-shard.json"
  rm -f "$manifest"
  args+=(--nam-ci-shard "$mode" "$NAM_CI_SHARD_INDEX" "$NAM_CI_SHARD_COUNT" "$manifest")
fi

# Check the JUnit and shard coverage guards before running pytest.
python3 -m unittest discover -s "$root/.github/scripts"

junit="$out/junit-$suite-$mode.xml"
backends="$out/backends-$suite-$mode.json"
rm -f "$junit" "$backends"
cd "$root/$dir"
echo "== $suite ($mode) in $dir, Python ${UV_PYTHON:-default}, NAM_TEST_NEO4J_URI=$NAM_TEST_NEO4J_URI"
uv sync --locked ${sync[@]+"${sync[@]}"}
python=$(uv run --no-sync python -c 'import platform; print(platform.python_version())')
if [[ $suite == library && $python == 3.13.* && ${NAM_COVERAGE:-} == 1 ]]; then
  args+=(--cov --cov-branch)
  if [[ -n ${NAM_CI_SHARD_INDEX:-} ]]; then
    # Use a visible filename so the JUnit artifact also includes the raw data.
    export COVERAGE_FILE="$out/coverage.data"
    args+=(--cov-report=)
  else
    args+=(--cov-report=xml:coverage.xml)
  fi
fi
if [[ $suite == library ]] && uv run --no-sync python -c 'import sys; sys.exit(sys.version_info >= (3, 12))'; then
  # Below Python 3.12 only: the one test that checks isinstance behaviour Python 3.12 brought.
  check+=(--allow 'tests\.test_memory_protocols::test_runtime_checks_see_only_real_attributes'
                  'relies on isinstance behaviour from Python 3\.12: .*')
fi

status=0
PYTHONPATH="$root/.github/scripts" NAM_CI_BACKENDS_FILE="$backends" \
  uv run --no-sync python -m pytest -p nam_ci_backends -rfE --durations=10 --junitxml="$junit" "${args[@]}" || status=$?

python3 "$root/.github/scripts/check_junit.py" "$junit" --suite "$suite ($mode, Python $python)" \
  --backends "$backends" ${check[@]+"${check[@]}"} || status=1

if [[ -n $docs_test_id ]]; then
  docs_junit="$out/junit-$suite-docs-$mode.xml"
  rm -f "$docs_junit"
  if [[ -n $docs_module ]]; then
    # The documentation examples that need this adapter, in its environment (the root's pytest
    # settings apply, so pytest warns that it does not know the root's pytest-asyncio options).
    # Each group whose `requires` names this adapter's module must have a passing case, and
    # there must be at least one such group; no skip but the other adapter's is accepted.
    echo "== documentation examples needing $suite ($mode)"
    required=()
    patterns=$(uv run --no-sync python "$root/tests/test_docs_examples.py" --required-passes "$docs_module") || status=1
    while IFS= read -r pattern; do
      [[ -n $pattern ]] && required+=(--require-pass "$pattern")
    done <<< "$patterns"
    if [[ ${#required[@]} -eq 0 ]]; then
      echo "::error::$suite documentation examples: no documentation group requires $docs_module"
      required=(--require-pass "no documentation group requires $docs_module")  # matches no test: the check fails too
      status=1
    fi
    docs_check+=("${required[@]}")
  fi
  env ${docs_env[@]+"${docs_env[@]}"} uv run --no-sync python -m pytest -p no:cacheprovider -rfEs --junitxml="$docs_junit" \
    "$root/tests/test_docs_examples.py::$docs_test_id" || status=$?
  python3 "$root/.github/scripts/check_junit.py" "$docs_junit" --suite "$docs_name ($mode, Python $python)" \
    "${docs_check[@]}" || status=1
fi
exit "$status"
