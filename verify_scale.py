"""Audit the scaled experiment. Default checks need only Python and NumPy."""

import argparse
import csv
import gzip
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from paths import ROOT, digest, dump, read
from scale_alignment import summarize
from scale_pairs import analyze_pairs, counterfactual, pairs
from scale_stats import analyze

FIELDS = ("image_id", "ref", "ann", "sid")


def read_ids(file):
    with file.open(encoding="utf8", newline="") as f:
        return [tuple(int(row[k]) for k in FIELDS) for row in csv.DictReader(f)]


def audit(folder):
    scores = read(folder / "scores.json")
    actual = analyze(folder / "val.csv")

    # Last bits of quantile/mean reductions can vary by platform.
    def same(a, b):
        if isinstance(a, dict):
            assert set(a) == set(b)
            for k in a:
                same(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b, strict=True):
                same(x, y)
        elif isinstance(a, float):
            assert math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)
        else:
            assert a == b

    same(actual, scores)
    if (folder / "alignment.json").exists():
        same(summarize(folder), read(folder / "alignment.json"))
    val = read_ids(folder / "val.csv")
    val_images = {x[0] for x in val}
    assert scores["images"] == len(val_images)
    vdata = None
    trainsets = {}
    trains = {}
    runs = list(scores["scores"])
    for name in list(runs):
        fw, stage = name.split("_")
        assert fw in {"torch", "jittor"} and stage in {"base", "tuned"}
        if stage == "tuned":
            runs.append(fw + "_train")
    for name in runs:
        fw, stage = name.split("_")
        p = read(folder / f"{name}_profile.json")
        a = p["args"]
        assert a["framework"] == fw and a["stage"] == stage
        assert p["data"]["size"] == a["size"]
        log = folder / f"{name}_steps.csv"
        assert digest(log) == p["steps_sha256"]
        with log.open(encoding="utf8", newline="") as f:
            steps = list(csv.DictReader(f))
        assert len(steps) == p["steps"] == math.ceil(p["examples"] / a["batch"])
        count = 0
        for i, row in enumerate(steps, 1):
            assert int(row["step"]) == i and int(row["offset"]) == count
            n = int(row["n"])
            assert n == min(a["batch"], p["examples"] - count)
            count += n
            assert math.isfinite(float(row["seconds"])) and float(row["seconds"]) >= 0
            if stage == "train":
                assert math.isfinite(float(row["bce"])) and float(row["bce"]) >= 0
            else:
                assert not row["bce"]
        assert count == p["examples"] == (a["limit"] or p["data"]["examples"])
        if stage == "train":
            assert p["trainable"] == 25518129 and p["data"]["which"] == "train"
            ids = read_ids(folder / f"{name}_ids.csv")
            assert len(ids) == len({x[1] for x in ids}) == len({x[3] for x in ids})
            assert val_images.isdisjoint(x[0] for x in ids)
            trainsets[fw] = ids
            trains[fw] = p
        else:
            assert p["trainable"] == 0 and p["data"]["which"] == "val"
            if vdata is None:
                vdata = p["data"]
            assert p["data"] == vdata
            ids = val
            if stage == "tuned":
                train = read(folder / f"{fw}_train_profile.json")
                assert (
                    p["trained_sha256"] == train["file_sha256"]
                    and train["args"]["size"] == a["size"]
                )
            else:
                assert p["trained_sha256"] is None
        assert count == len(ids) and p["images"] == len({x[0] for x in ids})
        assert p["objects"] == len({x[1] for x in ids})
        if not a["limit"]:
            assert p["images"] == p["data"]["images"] == a[p["data"]["which"]]
            assert p["objects"] == p["data"]["references"]
    if len(trainsets) == 2:
        left, right = trainsets.values()
        assert left == right, "The two training sequences must match, including their lengths"
        for k in ["batch", "lr", "seed", "size"]:
            assert trains["torch"]["args"][k] == trains["jittor"]["args"][k]
        assert trains["torch"]["data"] == trains["jittor"]["data"]
    print("Verified", len(val_images), "validation images,", len(val), "expressions.")
    for fw, ids in trainsets.items():
        print(
            fw,
            len({x[0] for x in ids}),
            "training images,",
            len(ids),
            "training examples,",
            trains[fw]["steps"],
            "optimizer steps.",
        )
    for name, r in scores["scores"].items():
        print(f"{name}: mIoU {r['mIoU']:.6f}%, oIoU {r['oIoU']:.6f}%")
    if (folder / "paired.json").exists():
        same(analyze_pairs(folder), read(folder / "paired.json"))
        print("Verified paired control.")
    return scores


def rescore(folder, predictions, write_pairs=False):
    """Independent of both ML frameworks, OpenCV, and any cached input tensors."""
    from scale_data import order
    from scale_pack import decode, ground_truth, rank

    val = order("val")
    lookup = {r["image_id"]: (r["h"], r["w"]) for r in val}
    gt = ground_truth("val", set(lookup))
    expected = [
        (im["image_id"], r["ref"], r["ann"], s[0])
        for im in val
        for r in im["refs"]
        for s in r["sentences"]
    ]
    ids = read_ids(folder / "val.csv")
    assert ids == expected[: len(ids)]
    for path in folder.glob("*_train_ids.csv"):
        actual = read_ids(path)
        n = read(folder / path.name.replace("_ids.csv", "_profile.json"))["data"]["images"]
        first, extra = [], []
        for im in order("train")[:n]:
            for j, r in enumerate(sorted(im["refs"], key=lambda ref: rank("object", ref["ref"]))):
                text = r["sentences"]
                sid = text[rank("sentence", r["ref"]) % len(text)][0]
                (first if j == 0 else extra).append((im["image_id"], r["ref"], r["ann"], sid))
        expected = first + sorted(extra, key=lambda x: rank("rest", x[1]))
        assert actual == expected[: len(actual)]
    names = list(read(folder / "scores.json")["scores"])
    lookup_other = pairs(val)
    paired = []
    with ExitStack() as stack, (folder / "val.csv").open(encoding="utf8", newline="") as f:
        streams = {
            k: stack.enter_context(gzip.open(predictions / (k + ".bits.gz"), "rb")) for k in names
        }
        previous = None
        for idx, row in enumerate(csv.DictReader(f)):
            im, _, ann, _ = ids[idx]
            h, w = lookup[im]
            assert h * w == int(row["pixels"])
            if ann != previous:
                mask = decode(gt[ann], h, w).reshape(-1).astype(bool)
                previous = ann
            preds = {}
            for k, stream in streams.items():
                length = (h * w + 7) // 8
                raw = stream.read(length)
                assert len(raw) == length
                pred = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=h * w).astype(bool)
                preds[k] = pred
                assert np.count_nonzero(mask & pred) == int(row[k + "_I"])
                assert np.count_nonzero(mask | pred) == int(row[k + "_U"])
            for stage in ("base", "tuned"):
                if stage + "_xor" in row:
                    assert np.count_nonzero(
                        preds["torch_" + stage] ^ preds["jittor_" + stage]
                    ) == int(row[stage + "_xor"])
            sid = int(row["sid"])
            if sid in lookup_other:
                other_id, category = lookup_other[sid]
                other = decode(gt[other_id], h, w).reshape(-1).astype(bool)
                paired.append(counterfactual(row, preds, other, category, other_id))
        assert all(stream.read(1) == b"" for stream in streams.values())
    if write_pairs:
        assert len(ids) == sum(len(r["sentences"]) for im in val for r in im["refs"])
        assert len(paired) == len(lookup_other)
        with (folder / "pairs.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=paired[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(paired)
        dump(folder / "paired.json", analyze_pairs(folder))
    if (folder / "pairs.csv").exists():
        with (folder / "pairs.csv").open(encoding="utf8", newline="") as f:
            assert paired == [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    print(
        "Verified split membership, selected sentences and",
        len(ids) * len(names),
        "masks against COCO polygons.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "results/scale")
    p.add_argument(
        "--write-pairs",
        action="store_true",
        help="Create pair diagnostics for a new complete run",
    )
    p.add_argument(
        "--predictions", type=Path, help="Directory with the *.bits.gz files from scale_eval.py"
    )
    args = p.parse_args()
    if args.write_pairs and not args.predictions:
        p.error("--write-pairs needs --predictions")
    audit(args.folder)
    if args.predictions:
        rescore(args.folder, args.predictions, args.write_pairs)
    print("PASS")
