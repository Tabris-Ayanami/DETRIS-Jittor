"""Stream RefCOCO into reusable uint8 arrays, keeping all references per image."""

import argparse
import hashlib
import json
import sys
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
from pycocotools import mask as coco

from inputs import MEAN, STD, encode, warp_rgb
from paths import ASSETS, UPSTREAM, digest, dump
from scale_data import SCALE, order


def ground_truth(which, wanted):
    file = "validation.parquet" if which == "val" else "train.parquet"
    result = {}
    for batch in pq.ParquetFile(ASSETS / file).iter_batches(
        1024, columns=["image_id", "ann_id", "raw_anns"]
    ):
        for row in batch.to_pylist():
            if row["image_id"] not in wanted:
                continue
            ann = json.loads(row["raw_anns"])
            assert ann["id"] == row["ann_id"] and ann["image_id"] == row["image_id"]
            result[ann["id"]] = ann["segmentation"]
    return result


def decode(polygons, h, w):
    a = coco.decode(coco.merge(coco.frPyObjects(polygons, h, w)))
    assert a.any()
    return a


def rank(tag, key):
    return int.from_bytes(hashlib.sha256(f"DETRIS-2026/{tag}/{key}".encode()).digest(), "big")


def pack(which, n, size, enc):
    train = which == "train"
    rows = order(which)
    if not 0 < n <= len(rows):
        raise ValueError(f"invalid {which} count: {n}")
    rows = rows[:n]
    dest = SCALE / f"{size}-{which}-{n}"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "ready.json").unlink(missing_ok=True)
    gt = ground_truth(which, {x["image_id"] for x in rows}) if train else None
    refs = sum(len(im["refs"]) for im in rows)
    dim = size // 14 * 4

    def array(name, shape):
        return np.lib.format.open_memmap(
            dest / (name + ".npy"), mode="w+", dtype="uint8", shape=shape
        )

    images = array("images", (n, 3, size, size))
    if train:
        targets = array("mask", (refs, 1, dim, dim))
    data = []
    inverse = []
    shapes = []
    start = time.monotonic()
    index = 0
    for i, im in enumerate(rows):
        rgb = cv2.cvtColor(cv2.imread(str(ASSETS / "images" / im["image"])), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        assert (h, w) == (im["h"], im["w"])
        img, mat, inv = warp_rgb(rgb, size)
        images[i] = img.transpose(2, 0, 1)
        inverse.append(inv)
        shapes.append((h, w))
        objects = im["refs"]
        if train:
            objects = sorted(objects, key=lambda r: rank("object", r["ref"]))
        for j, r in enumerate(objects):
            txt = r["sentences"]
            if train:
                # Like the upstream Dataset, use one sentence per reference in one epoch.
                txt = [txt[rank("sentence", r["ref"]) % len(txt)]]
                mask = decode(gt[r["ann"]], h, w)
                plane = cv2.warpAffine(mask * 255, mat, (size, size), flags=cv2.INTER_LINEAR)
                targets[index, 0] = cv2.resize(plane, (dim, dim), interpolation=cv2.INTER_NEAREST)
            for sid, sentence in txt:
                data.append(
                    (j, i, im["image_id"], r["ref"], r["ann"], sid, index, encode(sentence, enc))
                )
            index += 1
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(
                which,
                i + 1,
                n,
                "images",
                len(data),
                "examples",
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
    assert index == refs
    if train:
        # First pass covers every image once, then shuffle the remaining objects.
        data.sort(key=lambda v: (v[0] != 0, v[1] if v[0] == 0 else rank("rest", v[3])))
        targets.flush()
    images.flush()
    fields = ["ordinal", "idx", "image_id", "ref", "ann", "sid", "target", "words"]
    payload = {
        key: np.asarray(values, dtype=np.int32)
        for key, values in zip(fields, zip(*data), strict=True)
    }
    assert len(set(payload["sid"])) == len(data)
    np.savez(
        dest / "data.npz",
        **payload,
        inv=inverse,
        shape=np.int32(shapes),
        mean=np.float32(MEAN),
        std=np.float32(STD),
    )
    files = ["data.npz", "images.npy"] + (["mask.npy"] if train else [])
    dump(
        dest / "ready.json",
        {
            "which": which,
            "size": size,
            "images": n,
            "references": refs,
            "examples": len(data),
            "sha256": {f: digest(dest / f) for f in files},
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, choices=[224, 448], default=448)
    p.add_argument("--train", type=int, default=16994)
    p.add_argument("--val", type=int, default=1500)
    args = p.parse_args()
    cv2.setNumThreads(1)
    sys.path.insert(0, str(UPSTREAM))
    from utils.simple_tokenizer import SimpleTokenizer

    enc = SimpleTokenizer()
    for which, n in (("val", args.val), ("train", args.train)):
        if n:
            pack(which, n, args.size, enc)


if __name__ == "__main__":
    main()
