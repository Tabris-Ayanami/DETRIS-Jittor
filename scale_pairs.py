"""Use one fixed pair of same-category objects in every eligible validation image."""

import csv
import itertools

import numpy as np


def pairs(images):
    """Equivalent to prepare.paired() and first sentence, without a count cutoff."""
    lookup = {}
    for im in images:
        objects = sorted(im["refs"], key=lambda r: r["ref"])
        for a, b in itertools.combinations(objects, 2):
            if a["category"] == b["category"] and a["ann"] != b["ann"]:
                for x, y in [(a, b), (b, a)]:
                    lookup[x["sentences"][0][0]] = (y["ann"], x["category"])
                break
    return lookup


def counterfactual(row, preds, other, category, other_id):
    result = {k: int(row[k]) for k in ("image_id", "sid", "ann")}
    result.update(category=category, other_ann=other_id)
    for key, pred in preds.items():
        result[key + "_other_I"] = int(np.count_nonzero(pred & other))
        result[key + "_other_U"] = int(np.count_nonzero(pred | other))
    return result


def analyze_pairs(folder):
    with (folder / "val.csv").open(encoding="utf8", newline="") as f:
        val = {r["sid"]: r for r in csv.DictReader(f)}
    with (folder / "pairs.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and len({r["image_id"] for r in rows}) * 2 == len(rows)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["image_id"] == b["image_id"] and a["category"] == b["category"]
        assert a["ann"] == b["other_ann"] and b["ann"] == a["other_ann"] and a["ann"] != b["ann"]
        for r in (a, b):
            assert all(val[r["sid"]][field] == r[field] for field in ("ann", "image_id"))
    result = {
        "images": len(rows) // 2,
        "categories": len({r["category"] for r in rows}),
        "metrics": {},
    }
    for key in rows[0]:
        if not key.endswith("_other_I"):
            continue
        name = key.removesuffix("_other_I")

        def iou(r, k):
            inter, union = int(r[k + "_I"]), int(r[k + "_U"])
            assert 0 <= inter <= union and union > 0
            return inter / (union + 1e-6)

        own = np.array([iou(val[r["sid"]], name) for r in rows])
        swapped = np.array([iou(r, name + "_other") for r in rows])
        hits = (own > 0.5).reshape(-1, 2).sum(axis=1)
        result["metrics"][name] = {
            "correct_mIoU": float(own.mean() * 100),
            "swapped_mIoU": float(swapped.mean() * 100),
            "both_hit": int((hits == 2).sum()),
            "one_hit": int((hits == 1).sum()),
            "zero_hit": int((hits == 0).sum()),
            "both_prefer_own": int((own > swapped).reshape(-1, 2).all(axis=1).sum()),
        }
    return result
