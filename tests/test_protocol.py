"""CPU tests for sample selection, geometrical conventions and paired metrics."""

import unittest

import numpy as np
import torch

from evaluate import overlap, pair_metrics, probs
from inputs import encode, image_input
from paths import selected
from verify import check_order


class Protocol(unittest.TestCase):
    def test_keep_eot(self):
        class BPE:
            def __init__(self):
                self.encoder = {"<|startoftext|>": 49406, "<|endoftext|>": 49407}

            def encode(self, text):
                return list(range(len(text)))

        a = encode("01234567890123456789", BPE())
        self.assertEqual(a.shape, (17,))
        self.assertEqual(a[-1], 49407)
        self.assertEqual(a[15], 14)
        self.assertEqual(encode("abc", BPE()).tolist()[4:], [49407] + [0] * 12)

    def test_affine(self):
        for h, w in [(481, 640), (640, 381), (512, 512)]:
            x, mat, inv = image_input(np.zeros((h, w, 3), np.uint8), 224)
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape, (3, 224, 224))
            self.assertTrue(
                np.allclose(inv @ np.vstack([mat, (0, 0, 1)]), np.eye(2, 3), atol=1e-6)
            )

    def test_nearest_target(self):
        import cv2

        mask = np.random.default_rng(4).random((224, 224), dtype=np.float32)
        a = torch.nn.functional.interpolate(
            torch.from_numpy(mask[None, None]), (64, 64), mode="nearest"
        )[0, 0].numpy()
        np.testing.assert_array_equal(
            a, cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        )

    def test_sigmoid_before_resize(self):
        z = np.zeros((1, 1, 64, 64), np.float32)
        z[:, :, :, :32] = -10.0
        p = probs(z, 224, np.eye(2, 3), (224, 224))
        self.assertAlmostEqual(float(p[0, 0]), 1 / (1 + np.exp(10)), places=6)
        self.assertAlmostEqual(float(p[0, -1]), 0.5, places=6)
        self.assertEqual(overlap(p > 0.35, p > 0.35)[:2], ((p > 0.35).sum(),) * 2)

    def test_pairs_and_averaging(self):
        scores = [
            {"a_iou": i / u, "a_I": i, "a_U": u, "a_other": 0.1}
            for i, u in [(4, 5), (1, 2), (9, 10), (4, 5)]
        ]
        m = pair_metrics(scores, "a")
        self.assertEqual(m["hits"], 3)  # exactly .5 is excluded
        self.assertEqual(m["two_hits"], 1)
        self.assertAlmostEqual(m["miou"], 0.75)
        self.assertAlmostEqual(m["oiou"], 18 / 22)

    def test_selection(self):
        for k in ("dinov2.blocks.1.norm1.weight", "neck.a.running_mean", "proj.bn.running_var"):
            self.assertFalse(selected(k, "all"))
        for k in (
            "dinov2.blocks.1.adapter.D_fc1.weight",
            "decoder.layers.1.self_attn.in_proj_bias",
            "txt_backbone.transformer.resblocks.1.adapter.D_fc1.bias",
            "proj.txt.weight",
        ):
            self.assertTrue(selected(k, "all"))
            self.assertFalse(selected(k, "none"))

    def test_bad_pairing(self):
        a = {"key": "train_1", "epoch": 1, "step": 1, "seconds": 0.1}
        b = dict(a, key="train_2")
        with self.assertRaises(AssertionError):
            check_order([[a], [b]], ["train_1"], 1)


if __name__ == "__main__":
    unittest.main()
