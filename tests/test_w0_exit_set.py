"""The W0 exit marker keeps every required test in one selectable set."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.w0_exit

RECORDINGS = [
    "tests/test_off_means_unchanged.py::test_off_means_unchanged",
    "tests/test_off_means_unchanged_reasoning.py::test_off_means_unchanged_for_reasoning",
    "tests/test_key_scope_off_unchanged.py::test_with_user_keys_everything_is_byte_identical_to_the_recording",
    "tests/test_learn_judged_off_unchanged.py::test_with_the_switch_off_learn_is_byte_identical_to_the_recording",
    "tests/test_outcome_off_unchanged.py::test_with_the_outcome_stage_off_everything_is_byte_identical_to_the_recording",
    "tests/test_outcome_v1_unchanged.py::test_outcome_v1_selected_is_byte_identical_to_before_outcome_v2",
    "tests/test_traces_unchanged.py::test_context_with_traces_on_is_byte_identical_to_the_recording",
    "tests/test_write_properties_off.py::test_write_stages_unchanged_with_property_resolution_off",
]

RECORDING_TABLE = [
    "tests/test_recording_compatibility.py::test_the_translation_tables_evidence_entries_land_where_the_recordings_hold_them",
    "tests/test_recording_compatibility.py::test_each_stored_change_is_held_by_every_recording_it_names_and_translated_away",
    "tests/test_recording_compatibility.py::test_each_trace_fulltext_read_has_a_recorded_vector_read_and_is_translated_in",
    "tests/test_recording_compatibility.py::test_each_statement_sent_before_a_recorded_one_lands_before_each_of_them",
]

FULLTEXT_CROWDING = [
    "tests/test_fulltext_crowding.py::test_with_the_defaults_the_hit_is_lost_and_the_leg_says_crowded",
    "tests/test_fulltext_crowding.py::test_with_fulltext_max_fetch_set_the_leg_reads_deeper_and_finds_the_hit",
    "tests/test_fulltext_crowding.py::test_a_ceiling_below_the_crowd_still_reports_crowded_at_the_last_fetch",
    "tests/test_fulltext_crowding.py::test_a_ceiling_below_the_first_fetch_reads_once",
    "tests/test_fulltext_crowding.py::test_context_flags_its_message_leg_and_finds_the_line_with_the_ceiling",
    "tests/test_fulltext_crowding.py::test_fact_search_is_flagged_and_found_the_same_way",
    "tests/test_fulltext_crowding.py::test_the_context_entity_anchor_leg_is_flagged_and_found_the_same_way",
    "tests/test_fulltext_crowding.py::test_a_conversation_scoped_search_crowded_by_the_users_other_conversations_is_flagged",
    "tests/test_fulltext_crowding.py::test_a_short_leg_from_a_page_that_is_not_full_is_not_crowded",
    "tests/test_fulltext_crowding.py::test_a_fetch_past_the_engines_rows_raises_before_any_query",
    "tests/test_fulltext_crowding.py::test_skipped_leaves_a_crowded_leg_out_and_crowded_names_it",
    "tests/test_fulltext_crowding.py::test_recall_finds_a_crowded_skill_by_reading_deeper_as_before",
]

REPLAYS_AND_PLAN = [
    "tests/test_caller_ids.py::test_a_replay_returns_the_stored_record_and_changes_nothing",
    "tests/test_caller_ids.py::test_the_same_id_with_other_values_is_refused_and_writes_nothing",
    "tests/test_memory.py::test_replaying_a_write_changes_nothing",
    "tests/test_query_plans.py::test_no_scoped_statement_scans_where_an_index_could_serve_it",
]

APPROVED_ADDITIONS = [
    "tests/test_flush_scope.py::test_scoped_then_unscoped_equals_unscoped_alone",
    "tests/test_forget_user_batched.py::test_forgets_50000_messages_in_bounded_transactions",
]

REQUIRED = RECORDINGS + RECORDING_TABLE + FULLTEXT_CROWDING + REPLAYS_AND_PLAN + APPROVED_ADDITIONS


def test_the_w0_exit_marker_selects_every_required_part(tmp_path):
    root = Path(__file__).resolve().parents[1]
    manifest = tmp_path / "collected.json"
    collection_script = """
import json
import sys
from pathlib import Path

import pytest


class CollectNodeIds:
    def pytest_collection_finish(self, session):
        Path(sys.argv[1]).write_text(json.dumps([item.nodeid for item in session.items]))


raise SystemExit(pytest.main(["--collect-only", "-q", "-m", "w0_exit"], plugins=[CollectNodeIds()]))
"""
    collected = subprocess.run(
        [sys.executable, "-c", collection_script, str(manifest)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert collected.returncode == 0, collected.stdout + collected.stderr
    selected = {nodeid.partition("[")[0] for nodeid in json.loads(manifest.read_text())}
    assert set(REQUIRED) <= selected, f"missing from the W0 exit set: {sorted(set(REQUIRED) - selected)}"
