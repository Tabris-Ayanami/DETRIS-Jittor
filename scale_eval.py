"""Score raw results at native image size, retaining one row per validation expression."""

import argparse
import gzip
import shutil
import time
from contextlib import ExitStack

import cv2
import numpy as np
import torch

from evaluate import compare_tensors, overlap, probs, table
from paths import WORK, digest, dump, read
from scale_pack import decode, ground_truth
from scale_stats import analyze

SCALE = WORK / "scale"


def collect(run, dest, keys, source, info):
    arrays = {}
    training = []
    for name in keys:
        fw, stage = name.split("_")
        assert fw in ("jittor", "torch") and stage in ("base", "tuned")
        folder = run / fw / stage
        profile = read(folder / "profile.json")
        assert profile["data"] == info and profile["args"]["framework"] == fw
        assert profile["args"]["stage"] == stage
        path = folder / "logits.npy"
        assert digest(path) == profile["file_sha256"]
        a = np.load(path, mmap_mode="r")
        assert len(a) == profile["examples"]
        arrays[name] = a
        if stage == "tuned":
            assert (
                read(run / fw / "train/profile.json")["file_sha256"] == profile["trained_sha256"]
            )
            training.append(fw)
    for name in list(keys) + [x + "_train" for x in training]:
        fw, stage = name.split("_")
        folder = run / fw / stage
        p = read(folder / "profile.json")
        assert digest(folder / "steps.csv") == p["steps_sha256"]
        for f in ["profile.json", "steps.csv"]:
            shutil.copyfile(folder / f, dest / (name + "_" + f))
        if stage == "train":
            assert p["args"]["framework"] == fw
            src = SCALE / f"{p['data']['size']}-train-{p['data']['images']}"
            assert read(src / "ready.json") == p["data"]
            with np.load(src / "data.npz") as d:
                cols = ["image_id", "ref", "ann", "sid"]
                ids = np.column_stack([d[k][: p["examples"]] for k in cols])
                assert set(ids[:, 0]).isdisjoint(set(source["image_id"]))
                np.savetxt(
                    dest / (name + "_ids.csv"),
                    ids,
                    fmt="%d",
                    delimiter=",",
                    header=",".join(cols),
                    comments="",
                )
    if len(training) == 2:
        with (
            np.load(run / "torch/train/gradient.npz") as a,
            np.load(run / "jittor/train/gradient.npz") as b,
        ):
            assert set(a.files) == set(b.files)
            dump(dest / "first_gradients.json", {k: compare_tensors(a[k], b[k]) for k in a.files})
    assert len({len(a) for a in arrays.values()}) == 1
    return arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--val", type=int, default=1500)
    p.add_argument("--run", default="full")
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["torch_base", "jittor_base", "torch_tuned", "jittor_tuned"],
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = time.monotonic()
    folder = SCALE / f"{args.size}-val-{args.val}"
    run = SCALE / args.run
    dest = run / "evidence"
    dest.mkdir(parents=True, exist_ok=True)
    info = read(folder / "ready.json")
    assert digest(folder / "data.npz") == info["sha256"]["data.npz"]
    with np.load(folder / "data.npz") as f:
        d = dict(f)
    arrays = collect(run, dest, args.conditions, d, info)
    total = len(next(iter(arrays.values())))
    polygons = ground_truth("val", set(d["image_id"][:total]))
    with ExitStack() as stack:
        # These compact, original-resolution predictions stay outside the public results.
        files = {
            name: stack.enter_context(gzip.open(run / (name + ".bits.gz"), "wb", compresslevel=3))
            for name in arrays
        }
        rows = score(args, d, arrays, polygons, total, files, start)
    path = dest / "val.csv"
    table(path, rows)
    result = analyze(path)
    dump(dest / "scores.json", result)
    print(result, flush=True)


def score(args, d, arrays, polygons, total, files, start):
    rows = []
    previous = None
    for i in range(total):
        idx = d["idx"][i]
        shape = tuple(int(x) for x in d["shape"][idx])
        row = {k: int(d[k][i]) for k in ("image_id", "ref", "ann", "sid")}
        row["pixels"] = shape[0] * shape[1]
        if row["ann"] != previous:
            mask = decode(polygons[row["ann"]], *shape)
            previous = row["ann"]
        preds = {}
        for name, array in arrays.items():
            z = array[i : i + 1].copy()
            assert np.isfinite(z).all()
            pred = probs(z, args.size, d["inv"][idx], shape) > 0.35
            files[name].write(np.packbits(pred).tobytes())
            row[name + "_I"], row[name + "_U"], _ = overlap(pred, mask)
            preds[name] = pred
        for stage in ["base", "tuned"]:
            one, two = "jittor_" + stage, "torch_" + stage
            if one in preds and two in preds:
                row[stage + "_xor"] = int(np.count_nonzero(preds[one] != preds[two]))
        rows.append(row)
        if (i + 1) % 500 == 0 or i + 1 == total:
            print("scored", i + 1, total, round(time.monotonic() - start, 2), "s", flush=True)
    return rows


if __name__ == "__main__":
    main()
