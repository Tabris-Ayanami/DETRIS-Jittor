"""Recompute RefCOCO metrics from per-expression pixel counts with NumPy only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def analyze(path, samples=2000):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and len({r["sid"] for r in rows}) == len(rows)

    def values(key):
        return np.array([int(r[key]) for r in rows], np.int64)

    images, groups = np.unique(values("image_id"), return_inverse=True)
    refs = np.unique(values("ref"))
    n = len(images)
    out = {
        "images": n,
        "objects": len(refs),
        "expressions": len(rows),
        "scores": {},
        "paired_miou_pp": {},
    }
    # Cluster bootstrap: keep all expressions of each resampled image together.
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, n, (samples, n), dtype=np.int32)
    den = np.bincount(groups)[draw].sum(axis=1)
    bootstrap = {}
    for key in rows[0]:
        if not key.endswith("_I"):
            continue
        name = key[:-2]
        inter, union = values(key), values(name + "_U")
        assert np.all((inter >= 0) & (inter <= union) & (union > 0) & (union <= values("pixels")))
        iou = inter / (union + 1e-6)
        boot = np.bincount(groups, weights=iou)[draw].sum(axis=1) * 100 / den
        bootstrap[name] = boot
        out["scores"][name] = {
            "mIoU": float(iou.mean() * 100),
            "oIoU": float(inter.sum() / union.sum() * 100),
            "Pr50": float((iou > 0.50).mean() * 100),
            "Pr70": float((iou > 0.70).mean() * 100),
            "Pr90": float((iou > 0.90).mean() * 100),
            "mIoU_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    for a, b in [
        ("jittor_base", "torch_base"),
        ("jittor_tuned", "jittor_base"),
        ("torch_tuned", "torch_base"),
        ("jittor_tuned", "torch_tuned"),
    ]:
        if a in bootstrap and b in bootstrap:
            out["paired_miou_pp"][a + "-" + b] = {
                "delta": out["scores"][a]["mIoU"] - out["scores"][b]["mIoU"],
                "ci95": np.quantile(bootstrap[a] - bootstrap[b], [0.025, 0.975]).tolist(),
            }
    for key in rows[0]:
        if key.endswith("_xor"):
            diff = values(key)
            assert np.all((diff >= 0) & (diff <= values("pixels")))
            out[key] = {
                "changed_pixels": int(diff.sum()),
                "pixels": int(values("pixels").sum()),
                "identical_masks": int((diff == 0).sum()),
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "table", nargs="?", type=Path, default=Path(__file__).parent / "results/scale/val.csv"
    )
    a = p.parse_args()
    results = analyze(a.table)
    print(json.dumps(results, indent=2, allow_nan=False))
    check = a.table.with_name("scores.json")
    if check.exists():
        assert results == json.loads(check.read_text(encoding="utf8"))
        print("PASS: reproduced scores, paired differences and confidence intervals.")
