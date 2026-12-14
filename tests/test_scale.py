"""Check the scaled result protocol with small artificial masks, no network or checkpoints."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from inputs import MEAN, STD, image_input, warp_rgb
from scale_alignment import summarize
from scale_pairs import analyze_pairs, counterfactual, pairs
from scale_run import batch
from scale_stats import analyze


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


class Scale(unittest.TestCase):
    def test_same_examples_for_every_loss_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = [{"sid": i} for i in range(3)]
            for fw, loss in [("torch", 0.25), ("jittor", 0.5)]:
                table(folder / f"{fw}_train_ids.csv", data)
                table(
                    folder / f"{fw}_train_steps.csv",
                    [{"n": 2, "bce": loss}, {"n": 1, "bce": 1.0}],
                )
            result = summarize(folder)
            self.assertEqual(result["torch"]["mean_bce"], 0.5)
            self.assertEqual(result["abs_bce_diff"]["mean"], 0.125)
            self.assertEqual(result["abs_bce_diff"]["max_step"], 1)
            for mismatch in (data[::-1], data[:-1]):
                table(folder / "jittor_train_ids.csv", mismatch)
                with self.assertRaises(AssertionError):
                    summarize(folder)

    def test_packed_equals_single(self):
        rgb = np.random.default_rng(29).integers(0, 256, (49, 61, 3), dtype=np.uint8)
        warped, _, _ = warp_rgb(rgb, 224)
        imgs = np.stack([warped.transpose(2, 0, 1), np.zeros((3, 224, 224), np.uint8)])
        d = {
            "idx": np.array([1, 0]),
            "mean": np.float32(MEAN),
            "std": np.float32(STD),
            "target": np.array([1, 0]),
            "words": np.arange(34).reshape(2, 17),
        }
        masks = np.array([[[[255]]], [[[0]]]], np.uint8)
        x, words, y = batch(d, imgs, masks, np.array([1, 0]))
        np.testing.assert_array_equal(x[0], image_input(rgb, 224)[0])
        np.testing.assert_array_equal(y.ravel(), [1, 0])
        self.assertEqual(words[0, 0], 17)
        self.assertEqual(x.dtype, np.float32)

    def test_annotation_order_not_model_output(self):
        def obj(ref, category):
            return {
                "ref": ref,
                "ann": 100 + ref,
                "category": category,
                "sentences": [[10 * ref, "test"]],
            }

        inputs = [
            {"refs": [obj(5, 3), obj(3, 4), obj(4, 3), obj(2, 3), obj(1, 9)]},
            {"refs": [obj(9, 9)]},
        ]
        self.assertEqual(pairs(inputs), {20: (104, 3), 40: (102, 3)})

    def test_exact_threshold_and_clustering(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i, (im, I, U) in enumerate([(1, 1, 2), (1, 1, 2), (2, 6, 6)]):
                rows.append(
                    {
                        "image_id": im,
                        "ref": i,
                        "ann": i,
                        "sid": i,
                        "pixels": 10,
                        "torch_base_I": I,
                        "torch_base_U": U,
                        "jittor_base_I": I,
                        "jittor_base_U": U,
                        "base_xor": 0,
                    }
                )
            path = Path(tmp) / "val.csv"
            table(path, rows)
            result = analyze(path)
            self.assertEqual(result["images"], 2)
            self.assertAlmostEqual(result["scores"]["jittor_base"]["mIoU"], 200 / 3, places=4)
            self.assertAlmostEqual(result["scores"]["jittor_base"]["oIoU"], 80)
            self.assertAlmostEqual(result["scores"]["torch_base"]["Pr50"], 100 / 3)
            self.assertEqual(result["paired_miou_pp"]["jittor_base-torch_base"]["ci95"], [0, 0])
            self.assertEqual(result["base_xor"]["identical_masks"], 3)
            rows[2]["sid"] = 0
            table(path, rows)
            with self.assertRaises(AssertionError):
                analyze(path)

    def test_swap_the_ground_truth_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"image_id": 42, "sid": i, "ann": i, "jittor_base_I": 1, "jittor_base_U": 1}
                for i in [0, 1]
            ]
            table(root / "val.csv", rows)
            masks = np.eye(2, dtype=bool)
            swapped = [
                counterfactual(rows[i], {"jittor_base": masks[i]}, masks[1 - i], 1, 1 - i)
                for i in [0, 1]
            ]
            table(root / "pairs.csv", swapped)
            score = analyze_pairs(root)["metrics"]["jittor_base"]
            self.assertEqual(score["both_hit"], 1)
            self.assertEqual(score["swapped_mIoU"], 0)
            self.assertEqual(score["both_prefer_own"], 1)
