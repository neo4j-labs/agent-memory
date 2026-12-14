"""Focused checks for the library partition and aggregate coverage gate."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from library_shards import assign, check
from test_check_junit import case, junit

A = "tests.test_a::test_x[relate]"
B = "tests.test_b::test_x[relate]"
C = "tests.test_c::test_x[neo4j]"


class AssignTests(unittest.TestCase):
    def test_timing_weights_and_new_files_are_balanced_deterministically(self):
        counts = Counter({"big": 5, "new": 3, "b": 1, "a": 1})
        weights = {"a": 2, "b": 2, "big": 10}
        expected = {"big": 1, "new": 2, "a": 2, "b": 2}
        self.assertEqual(assign(counts, weights, 2), expected)
        self.assertEqual(assign(Counter(dict(reversed(list(counts.items())))), weights, 2), expected)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write_shard(self, index, selected, *, collected=(A, B), reported=None, folder=None):
        directory = self.directory / (folder or str(index))
        directory.mkdir()
        manifest = {"mode": "relate", "index": index, "count": 2, "selected": selected, "collected": collected}
        (directory / "library-relate-shard.json").write_text(json.dumps(manifest), encoding="utf-8")
        if reported is None:
            reported = selected
        (directory / "junit-library-relate.xml").write_text(
            junit(*(case(test) for test in reported)), encoding="utf-8"
        )

    def test_all_selected_tests_are_reported_once(self):
        self.write_shard(1, [A])
        self.write_shard(2, [B])
        self.assertEqual(check("relate", 2, self.directory), 2)

    def test_missing_shard_fails(self):
        self.write_shard(1, [A])
        with self.assertRaisesRegex(ValueError, "expected 2 shard manifests"):
            check("relate", 2, self.directory)

    def test_missing_junit_fails(self):
        self.write_shard(1, [A])
        self.write_shard(2, [B])
        (self.directory / "2/junit-library-relate.xml").unlink()
        with self.assertRaisesRegex(ValueError, "must have one JUnit report"):
            check("relate", 2, self.directory)

    def test_duplicate_shard_fails(self):
        self.write_shard(1, [A])
        self.write_shard(1, [B], folder="duplicate")
        with self.assertRaisesRegex(ValueError, "duplicate shard 1"):
            check("relate", 2, self.directory)

    def test_different_collections_fail(self):
        self.write_shard(1, [A])
        self.write_shard(2, [C], collected=[A, C])
        with self.assertRaisesRegex(ValueError, "shard 2 full collection"):
            check("relate", 2, self.directory)

    def test_overlapping_assignments_fail(self):
        self.write_shard(1, [A])
        self.write_shard(2, [A, B])
        with self.assertRaisesRegex(ValueError, "combined shard assignments"):
            check("relate", 2, self.directory)

    def test_incomplete_assignments_fail(self):
        self.write_shard(1, [A], collected=[A, B, C])
        self.write_shard(2, [B], collected=[A, B, C])
        with self.assertRaisesRegex(ValueError, "combined shard assignments"):
            check("relate", 2, self.directory)

    def test_wrong_junit_test_ids_fail(self):
        for reported in ([], [B, B], [C]):
            with self.subTest(reported=reported):
                with tempfile.TemporaryDirectory() as folder:
                    self.directory = Path(folder)
                    self.write_shard(1, [A])
                    self.write_shard(2, [B], reported=reported)
                    with self.assertRaisesRegex(ValueError, "shard 2 JUnit report"):
                        check("relate", 2, self.directory)
