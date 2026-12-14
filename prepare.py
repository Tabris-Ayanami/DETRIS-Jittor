"""Pin the public checkpoint and form disjoint RefCOCO train/val pairs before inference."""

import argparse
import collections
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from pycocotools import mask as coco

from inputs import encode, image_input
from paths import ASSETS, REV, UPSTREAM, WORK, digest, dump

META = "https://huggingface.co/datasets/jxu124/refcoco/resolve/9fba8200c5326e996f789191f095bd464ef1d09e/data/"
FILES = {
    "base_refcoco.pth": (
        "https://huggingface.co/thuteam/DETRIS/resolve/66c0bb229f860beed8e36b9518a96526616e4731/base/base_refcoco.pth",
        "f52c5b00b713281c7c894d17003bd641b11e2a9a993f41e44a4a06ad2ca431d5",
    ),
    "train.parquet": (
        META + "train-00000-of-00001-94431d5f4bd5b93f.parquet",
        "66ff9a728b7ee45b8a2d72061d244685a75ba4c90956e0640b0165e71cd5afaa",
    ),
    "validation.parquet": (
        META + "validation-00000-of-00001-bfeafdc84ca37aa2.parquet",
        "df03b1b16873f92727f3df010afb3c7260e8396a86592d3c4fee053daca08c05",
    ),
}
COCO = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"


def fetch(path, url, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not sha or digest(path) == sha):
        return
    tmp = path.with_suffix(path.suffix + ".part")
    for i in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 180)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for block in resp.iter_content(2**20):
                        f.write(block)
            if sha and digest(tmp) != sha:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
            tmp.replace(path)
            return
        except (requests.RequestException, ValueError):
            if i == 3:
                raise
            time.sleep(2**i)


def source():
    if not UPSTREAM.exists():
        UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/jiaqihuang01/DETRIS.git", str(UPSTREAM)],
            check=True,
        )
        subprocess.run(["git", "-C", str(UPSTREAM), "checkout", "--detach", REV], check=True)
    for command, expected in [
        (["rev-parse", "HEAD"], REV),
        (["status", "--porcelain", "-uno"], ""),
    ]:
        result = subprocess.check_output(
            ["git", "-C", str(UPSTREAM), *command], text=True
        ).strip()
        if result != expected:
            raise RuntimeError(f"Need a clean author checkout at {REV} in {UPSTREAM}")


def paired(split, count):
    # The source is in ref_id order. Group by image and category before reading any predictions.
    name = "train" if split == "train" else "validation"
    groups = collections.defaultdict(list)
    for batch in pq.ParquetFile(ASSETS / (name + ".parquet")).iter_batches(1024):
        for r in batch.to_pylist():
            assert r["split"] == split
            a = json.loads(r["raw_anns"])
            if isinstance(a["segmentation"], list) and not a["iscrowd"]:
                groups[(r["image_id"], r["category_id"])].append(r)
    seen, pairs = set(), []
    for group in sorted(groups.values(), key=lambda x: min(y["ref_id"] for y in x)):
        left = sorted(group, key=lambda x: x["ref_id"])
        image_id = left[0]["image_id"]
        if image_id in seen or len(left) < 2 or left[0]["ann_id"] == left[1]["ann_id"]:
            continue
        seen.add(image_id)
        pairs.append(left[:2])
        if len(pairs) == count:
            return pairs
    raise ValueError("Too few pairs")


def image_file(pair):
    info = json.loads(pair[0]["raw_image_info"])
    name = f"COCO_train2014_{info['id']:012d}.jpg"
    assert info["file_name"] == name
    path = ASSETS / "images" / name
    published = Path(__file__).resolve().parent / "results" / "manifest.json"
    known = {}
    if published.is_file():
        known = {
            m["image"]: m["sha256"] for m in json.loads(published.read_text(encoding="utf-8"))
        }
    fetch(path, COCO + name, known.get(name))
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8, help="number of train images")
    p.add_argument("--val", type=int, default=16, help="number of validation images")
    p.add_argument("--sizes", nargs="+", type=int, default=[224, 448])
    opt = p.parse_args()
    if opt.train <= 0 or opt.val <= 0:
        p.error("Both image counts must be positive")
    source()
    sys.path.insert(0, str(UPSTREAM))
    from utils.simple_tokenizer import SimpleTokenizer

    enc = SimpleTokenizer()
    for file, (url, sha) in FILES.items():
        fetch(ASSETS / file, url, sha)
    pairs = paired("train", opt.train) + paired("val", opt.val)
    assert len({pair[0]["image_id"] for pair in pairs}) == len(pairs)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(image_file, pairs))
    manifest = []
    for pair, path in zip(pairs, paths):
        info = json.loads(pair[0]["raw_image_info"])
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        assert (h, w) == (info["height"], info["width"])
        for r in pair:
            ann, sent = json.loads(r["raw_anns"]), r["sentences"][0]
            assert ann["id"] == r["ann_id"] and ann["image_id"] == r["image_id"]
            mask = coco.decode(coco.merge(coco.frPyObjects(ann["segmentation"], h, w)))
            assert mask.any()
            key = f"{r['split']}_{r['ref_id']}"
            tokens = encode(sent["sent"], enc)
            for size in opt.sizes:
                if size % 14 or size < 42:
                    raise ValueError("Use a side divisible by 14, at least 42")
                img, mat, inv = image_input(rgb, size)
                target = cv2.warpAffine(mask * 255, mat, (size, size), flags=cv2.INTER_LINEAR)
                dim = size // 14 * 4
                target = cv2.resize(target, (dim, dim), interpolation=cv2.INTER_NEAREST)
                out = WORK / str(size)
                out.mkdir(exist_ok=True)
                np.savez(
                    out / (key + ".npz"),
                    img=img[None],
                    word=tokens[None],
                    target=target[None, None].astype(np.float32) / 255,
                    gt=mask,
                    inv=inv,
                )
            manifest.append(
                {
                    "key": key,
                    "split": r["split"],
                    "image_id": r["image_id"],
                    "ann": r["ann_id"],
                    "ref": r["ref_id"],
                    "category": r["category_id"],
                    "sent_id": sent["sent_id"],
                    "text": sent["sent"],
                    "image": path.name,
                    "sha256": digest(path),
                }
            )
            print(key, r["image_id"], sent["sent"])
    dump(WORK / "manifest.json", manifest)


if __name__ == "__main__":
    main()
