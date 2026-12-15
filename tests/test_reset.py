"""Offline controls for the published reset experiment."""

import shutil
import tempfile
import unittest
from pathlib import Path

from paths import ROOT, dump, read, selected
from reset_check import table
from reset_report import rows, summarize

SOURCE = ROOT / "results/reset"


class ResetEvidence(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        for f in SOURCE.iterdir():
            if f.suffix in {".csv", ".json"}:
                shutil.copyfile(f, self.folder / f.name)

    def test_recompute_both_conditions(self):
        for path in (SOURCE, SOURCE / "projector"):
            self.assertEqual(summarize(path), read(path / "summary.json"))

    def test_projector_only(self):
        for k in ("proj.txt.bias", "proj.txt.weight"):
            self.assertTrue(selected(k, "projector"))
        for k in (
            "proj.vis.bias",
            "neck.a.weight",
            "proj.txt.running_var",
            "a.adapter.bias",
        ):
            self.assertFalse(selected(k, "projector"))

    def test_disallow_mixed_initialization(self):
        p = self.folder / "jittor_profile.json"
        dump(p, {**read(p), "init": read(SOURCE / "projector/manifest.json")["init"]})
        with self.assertRaises(AssertionError):
            summarize(self.folder)

    def test_disallow_wrong_step_order(self):
        p = self.folder / "torch_train.csv"
        log = rows(p)
        log[1]["key"] = log[0]["key"]
        table(p, log)
        with self.assertRaises(AssertionError):
            summarize(self.folder)

    def test_disallow_impossible_intersection(self):
        p = self.folder / "overlap.csv"
        scores = rows(p)
        scores[0]["jittor_after_I"] = int(scores[0]["target"]) + 1
        table(p, scores)
        with self.assertRaises(AssertionError):
            summarize(self.folder)

    def test_disallow_validation_image_in_training(self):
        p = self.folder / "manifest.json"
        metadata = read(p)
        for entry in metadata["rows"][:2]:
            entry["image"] = metadata["rows"][-1]["image"]
        dump(p, metadata)
        with self.assertRaises(AssertionError):
            summarize(self.folder)
