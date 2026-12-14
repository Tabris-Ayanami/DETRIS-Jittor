"""Offline arithmetic checks; --rescore also replays the 256 masks using public annotations."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from paths import ASSETS, ROOT, WORK, digest, read

BACKENDS = ("torch", "jittor")


def rows(file):
    with file.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log(file):
    return [json.loads(s) for s in file.read_text(encoding="utf-8").splitlines()]


def close(a, b, tol=1e-10):
    if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=tol):
        raise ValueError(f"{a} does not match {b}")


def check_order(logs, keys, epochs):
    assert len(logs[0]) == len(logs[1]) == epochs * len(keys)
    for e in range(epochs):
        block = logs[0][e * len(keys) : (e + 1) * len(keys)]
        assert sorted(r["key"] for r in block) == sorted(keys)
        assert all(r["epoch"] == e + 1 for r in block)
    for i, (a, b) in enumerate(zip(*logs), 1):
        assert a["key"] == b["key"] and a["step"] == b["step"] == i
        assert a["epoch"] == b["epoch"] and a["seconds"] > 0 and b["seconds"] > 0


def verify_profile(profile, steps, fingerprint):
    assert profile["manifest"] == fingerprint and profile["steps"] == len(steps)
    seq = [s["seconds"] for s in steps[2:]]
    close(profile["median_seconds_after_2"], np.median(seq))
    close(profile["samples_per_second_after_2"], len(seq) / sum(seq))


def rescore_data(val):
    import cv2
    from pycocotools import mask as coco

    from prepare import FILES, fetch, paired

    name = "validation.parquet"
    fetch(ASSETS / name, *FILES[name])
    gt = {}
    for item, ref in zip(
        val, (x for group in paired("val", len(val) // 2) for x in group), strict=True
    ):
        assert item["ann"] == ref["ann_id"] and item["image_id"] == ref["image_id"]
        assert item["text"] == ref["sentences"][0]["sent"] and item["ref"] == ref["ref_id"]
        raw = json.loads(ref["raw_image_info"])
        h, w = raw["height"], raw["width"]
        polys = json.loads(ref["raw_anns"])["segmentation"]
        gt[item["key"]] = coco.decode(coco.frPyObjects(polys, h, w)).any(2)
    cv2.setNumThreads(1)
    return gt


def check_masks(tensors, item, pair, row, gt, size):
    import cv2

    from evaluate import overlap, probs

    k = item["key"]
    h, w = gt[k].shape
    ratio = min(size / w, size / h)
    # Use the same corner-point convention as prepare.py including float32 rounding.
    x0, y0 = (size - ratio * w) * 0.5, (size - ratio * h) * 0.5
    src = np.float32([[x0, y0], [size - x0, y0], [x0, size - y0]])
    inv = cv2.getAffineTransform(src, np.float32([[0, 0], [w, 0], [0, h]]))
    preds = []
    for fw in BACKENDS:
        mask = probs(tensors[fw + "_" + k], size, inv, (h, w)) > 0.35
        preds.append(mask)
        intersection, union, iou = overlap(mask, gt[k])
        close(row[fw + "_I"], intersection)
        close(row[fw + "_U"], union)
        close(row[fw + "_iou"], iou)
        close(row[fw + "_other"], overlap(mask, gt[pair["key"]])[2])
    close(row["disagree"], (preds[0] != preds[1]).sum())


def verify(folder, rescore=False):
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Disable python -O.")
    summary = read(folder / "summary.json")
    manifest = read(folder / "manifest.json")
    fingerprint = digest(folder / "manifest.json")
    train = [r for r in manifest if r["split"] == "train"]
    val = [r for r in manifest if r["split"] == "val"]
    assert len(val) == 32 and len(train) == 16
    assert len({r["key"] for r in manifest}) == len(manifest)
    assert len({r["image_id"] for r in manifest}) == 24
    for p, q in zip(manifest[::2], manifest[1::2]):
        assert p["image_id"] == q["image_id"] and p["category"] == q["category"]
        assert p["ann"] != q["ann"] and p["split"] == q["split"]
    if rescore:
        import torch

        torch.set_num_threads(1)
        gt = rescore_data(val)
    for size, epochs in [(224, 3), (448, 1)]:
        layers = summary["layers"][str(size)]
        assert len(layers) == 10 and max(x["rel_l2"] for x in layers.values()) < 1e-3
        info = summary["train"][str(size)]
        logs = [log(folder / f"{size}_train_{fw}.jsonl") for fw in BACKENDS]
        check_order(logs, [r["key"] for r in train], epochs)
        losses = rows(folder / f"{size}_loss.csv")
        assert len(losses) == len(logs[0]) == info["steps"]
        gaps = []
        for i, r in enumerate(losses):
            assert r["key"] == logs[0][i]["key"]
            for fw, seq in zip(BACKENDS, logs):
                close(r[fw], seq[i]["bce"])
            gaps.append(abs(float(r["torch"]) - float(r["jittor"])))
            close(r["abs_gap"], gaps[-1])
        close(info["max_loss_gap"], max(gaps))
        close(info["mean_loss_gap"], np.mean(gaps))
        assert max(gaps) < 1e-3
        for fw, seq in zip(BACKENDS, logs):
            verify_profile(info["profiles"][fw], seq, fingerprint)
            for e, pair in info["epochs"].items():
                close(pair[fw], np.mean([r["bce"] for r in seq if r["epoch"] == int(e)]))
        grads = rows(folder / f"{size}_gradients.csv")
        assert len(grads) == 8 and min(float(r["cos"]) for r in grads) > 0.99
        close(info["min_gradient_cos"], min(float(r["cos"]) for r in grads))
        updates = rows(folder / f"{size}_updates.csv")
        assert sum(int(r["elements"]) for r in updates) == info["trainable"] == 25518129
        t = np.array([float(r["torch_norm"]) for r in updates])
        j = np.array([float(r["jittor_norm"]) for r in updates])
        c = np.array([float(r["cos"] or 0) for r in updates])
        close(info["delta_cos"], np.sum(t * j * c) / np.linalg.norm(t) / np.linalg.norm(j))
        assert info["delta_cos"] > 0.99
        print(f"{size} px: {len(gaps)} matched training steps, max BCE gap {max(gaps):.3g}")
        for stage in ("base", "tuned"):
            label = f"{size}_{stage}"
            metric = summary["validation"][label]
            records = rows(folder / (label + ".csv"))
            test = [log(folder / f"{label}_{fw}.jsonl") for fw in BACKENDS]
            check_order(test, [r["key"] for r in val], 1)
            assert len(records) == len(val) == metric["n"]
            with np.load(folder / (label + "_logits.npz")) as z:
                assert len(z.files) == len(val) * 2
                for i, (item, row) in enumerate(zip(val, records)):
                    k = item["key"]
                    assert (
                        row["key"] == test[0][i]["key"] == k and row["expression"] == item["text"]
                    )
                    a, b = [z[fw + "_" + k] for fw in BACKENDS]
                    assert a.shape == b.shape == (1, 1, size // 14 * 4, size // 14 * 4)
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    close(np.abs(a - b).mean(), row["logit_mae"], tol=1e-8)
                    if rescore:
                        check_masks(z, item, val[i ^ 1], row, gt, size)
            for fw, seq in zip(BACKENDS, test):
                verify_profile(metric["profiles"][fw], seq, fingerprint)
                m = metric[fw]
                intersection = np.array([int(r[fw + "_I"]) for r in records])
                union = np.array([int(r[fw + "_U"]) for r in records])
                other = np.array([float(r[fw + "_other"]) for r in records])
                iou = intersection / (union + 1e-6)
                assert np.all((intersection >= 0) & (intersection <= union) & (union > 0))
                close(m["miou"], iou.mean())
                close(m["oiou"], intersection.sum() / union.sum())
                close(m["swapped_miou"], other.mean())
                close(m["hits"], (iou > 0.5).sum())
                close(m["two_hits"], (iou > 0.5).reshape(-1, 2).all(1).sum())
                close(m["both_prefer_own"], (iou > other).reshape(-1, 2).all(1).sum())
                for t in (50, 70, 90):
                    close(m["pr" + str(t)], (iou > t / 100).mean())
            close(metric["disagree"], sum(int(r["disagree"]) for r in records))
            close(metric["pixels"], sum(int(r["pixels"]) for r in records))
            assert abs(metric["torch"]["miou"] - metric["jittor"]["miou"]) < 0.001
            assert metric["disagree"] / metric["pixels"] < 0.001
            print(
                f"  {stage}: Jittor mIoU {metric['jittor']['miou']:.6%}, {metric['disagree']} pixels differ"
            )
    print("PASS", "(recomputed masks)" if rescore else "(offline, no model execution)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "results")
    p.add_argument(
        "--fresh", action="store_true", help="check your own clean rerun from work/report"
    )
    p.add_argument(
        "--rescore", action="store_true", help="recompute masks from logits and RefCOCO metadata"
    )
    args = p.parse_args()
    verify(WORK / "report" if args.fresh else args.folder, args.rescore)
