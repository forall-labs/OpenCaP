"""The public release: every collection store resolves to a read-only arm."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from opencap.cells import Cell
from opencap.store import (FROZEN_STORES, NEVER_COLLECTED, PUBLIC_ARMS,
                           open_store, serialise, store_exists)

CELL = Cell("qwen3-4b", "S1", "cube_stack")


class TestReleasedStores(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        shard = Path(td.name) / "arms" / "main" / CELL.path()
        shard.parent.mkdir(parents=True)
        shard.write_bytes(serialise([{"state_id": 1, "success": True}]))
        p = mock.patch.dict(os.environ, {"OPENCAP_DATA": td.name})
        p.start()
        self.addCleanup(p.stop)

    def test_collection_name_and_arm_name_read_the_same_cells(self):
        for spec in ("hf:savoji/capx-ab-on-seeded", "opencap:main"):
            s = open_store(spec)
            # by name: another test reloads opencap.store, which makes a second class
            self.assertEqual(type(s).__name__, "ReleasedStore")
            self.assertEqual(s.completed(), {CELL})
            self.assertTrue(s.read_cell(CELL)[0]["success"])

    def test_a_released_store_never_touches_the_hub_to_exist(self):
        with mock.patch("huggingface_hub.HfApi", side_effect=AssertionError):
            self.assertTrue(store_exists("hf:savoji/capx-m1-seeded"))

    def test_a_released_store_is_read_only(self):
        with self.assertRaises(PermissionError):
            open_store("opencap:main").write_cell(CELL, [{"state_id": 1}])

    def test_never_collected_stores_read_as_empty(self):
        for repo in NEVER_COLLECTED:
            self.assertEqual(open_store(f"hf:{repo}").completed(), set())

    def test_a_missing_arm_is_an_error_not_an_empty_corpus(self):
        with self.assertRaises(FileNotFoundError):
            open_store("opencap:retry-loop").completed()

    def test_an_unknown_arm_is_refused(self):
        with self.assertRaises(ValueError):
            open_store("opencap:no-such-arm")

    def test_arms_are_distinct_and_frozen_ones_are_marked_retired(self):
        self.assertEqual(len(set(PUBLIC_ARMS.values())), len(PUBLIC_ARMS))
        for repo in FROZEN_STORES:
            self.assertTrue(PUBLIC_ARMS[repo].startswith("retired/"), repo)


if __name__ == "__main__":
    unittest.main()
