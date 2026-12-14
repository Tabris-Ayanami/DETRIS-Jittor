"""Acceptance check for the one-step, independent training/saving/loading workflow."""

import json

import numpy as np

from paths import WORK, read


def check():
    items = read(WORK / "manifest.json")
    k = next(r["key"] for r in items if r["split"] == "val")
    root = WORK / "224" / "smoke"
    losses, outputs = [], []
    for fw in ("torch", "jittor"):
        row = json.loads((root / fw / "train" / "steps.jsonl").read_text())
        assert row["key"] == items[0]["key"]
        losses.append(row["bce"])
        outputs.append(np.load(root / fw / "tuned" / (k + ".npy")))
    a, b = outputs
    assert a.shape == b.shape == (1, 1, 64, 64)
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    assert abs(losses[0] - losses[1]) < 1e-4 and rel < 1e-3
    print(f"PASS one train step, BCE {losses}, reload on {k}, relative L2 = {rel:.3g}")


if __name__ == "__main__":
    check()
