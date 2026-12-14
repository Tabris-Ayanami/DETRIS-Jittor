"""Take a reproducible, nested sample of disjoint RefCOCO images and download JPEGs only.
No model, score or image content is used for selection. Val is the entire val split by default.
"""

import argparse
import concurrent.futures
import hashlib
import io
import json
import threading
import time

import pyarrow.parquet as pq
import requests
from PIL import Image

from paths import ASSETS, WORK, digest, dump
from prepare import COCO, FILES, fetch

SCALE = WORK / "scale"
LOCAL = threading.local()


def order(which):
    name = "validation" if which == "val" else "train"
    file = name + ".parquet"
    fetch(ASSETS / file, *FILES[file])
    meta = {}
    for batch in pq.ParquetFile(ASSETS / file).iter_batches(1024):
        for row in batch.to_pylist():
            image_id = row["image_id"]
            raw = json.loads(row["raw_image_info"])
            assert which == row["split"] and raw["id"] == image_id
            ann = json.loads(row["raw_anns"])
            assert isinstance(ann["segmentation"], list) and not ann["iscrowd"]
            cur = meta.setdefault(
                image_id,
                {
                    "image_id": image_id,
                    "split": which,
                    "h": raw["height"],
                    "w": raw["width"],
                    "image": raw["file_name"],
                    "refs": [],
                },
            )
            assert cur["image"] == f"COCO_train2014_{image_id:012d}.jpg"
            cur["refs"].append(
                {
                    "ref": row["ref_id"],
                    "ann": row["ann_id"],
                    "category": row["category_id"],
                    "sentences": [[s["sent_id"], s["sent"]] for s in row["sentences"]],
                }
            )
    for item in meta.values():
        item["refs"].sort(key=lambda a: a["ref"])

    def key(i):
        return hashlib.sha256(f"DETRIS-2026/{which}/{i}".encode()).digest()

    return [meta[i] for i in sorted(meta, key=key)]


def download(item):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    file = ASSETS / "images" / item["image"]

    def check(raw):
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "JPEG" or im.size != (item["w"], item["h"]):
                raise ValueError(f"bad dimensions {file.name}")
            im.verify()
        if not raw.rstrip().endswith(b"\xff\xd9"):
            Image.open(io.BytesIO(raw)).load()

    if file.exists():
        check(file.read_bytes())
        return digest(file)
    for attempt in range(5):
        try:
            resp = LOCAL.session.get(COCO + file.name, timeout=(10, 35))
            resp.raise_for_status()
            raw = resp.content
            check(raw)
            tmp = file.with_suffix(".jpg.part")
            tmp.write_bytes(raw)
            tmp.replace(file)
            return hashlib.sha256(raw).hexdigest()
        except (requests.RequestException, ValueError, OSError) as exc:
            if attempt == 4:
                print("failed", file.name, str(exc)[:100], flush=True)
                return None
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=16994)
    p.add_argument("--val", type=int, default=1500)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    SCALE.mkdir(exist_ok=True, parents=True)
    (ASSETS / "images").mkdir(exist_ok=True, parents=True)
    sets = {s: order(s) for s in ["val", "train"]}
    assert not {r["image_id"] for r in sets["train"]} & {r["image_id"] for r in sets["val"]}
    for which, rows in sets.items():
        n = getattr(args, which)
        if n < 0 or n > len(rows):
            p.error(f"{which} count out of range 0 to {len(rows)}")
        if not n:
            continue
        rows = rows[:n]
        dump(SCALE / f"{which}-{n}.json", rows)
        print(
            which,
            n,
            "images",
            sum(len(x["refs"]) for x in rows),
            "refs",
            sum(len(r["sentences"]) for x in rows for r in x["refs"]),
            "expressions",
            flush=True,
        )
    if args.index_only:
        return
    errors = []
    # Fetch an initial train shard first to allow verification before the full transfer.
    tr, va = sets["train"][: args.train], sets["val"][: args.val]
    items = tr[:256] + va[:128] + tr[256:1024] + va[128:] + tr[1024:]
    start = time.monotonic()
    with (
        concurrent.futures.ThreadPoolExecutor(args.workers) as pool,
        (SCALE / f"images-{args.train}-{args.val}.sha256").open(
            "w", encoding="ascii", newline="\n"
        ) as f,
    ):
        for i, (item, h) in enumerate(zip(items, pool.map(download, items), strict=True), 1):
            if h:
                print(h, item["image"], file=f, flush=True)
            else:
                errors.append(item["image"])
            if i % 100 == 0 or i == len(items) or i == 10:
                print(
                    i,
                    "/",
                    len(items),
                    "errors",
                    len(errors),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if errors:
        raise RuntimeError(
            f"{len(errors)} missing files. Rerun to retry those images, do not substitute."
        )


if __name__ == "__main__":
    main()
