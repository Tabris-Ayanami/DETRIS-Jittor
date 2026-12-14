"""Batched DETRIS-B FP32 run on one packed split and one framework per process."""

import argparse
import csv
import math
import os
import platform
import time

import numpy as np

from paths import WORK, digest, dump, read
from run import Port, Reference

SCALE = WORK / "scale"


def inputs(folder):
    ready = read(folder / "ready.json")
    assert digest(folder / "data.npz") == ready["sha256"]["data.npz"]
    with np.load(folder / "data.npz") as f:
        data = dict(f)
    imgs = np.load(folder / "images.npy", mmap_mode="r")
    mask = np.load(folder / "mask.npy", mmap_mode="r") if ready["which"] == "train" else None
    assert len(imgs) == ready["images"] and len(data["sid"]) == ready["examples"]
    return ready, data, imgs, mask


def batch(data, imgs, mask, ids):
    x = imgs[data["idx"][ids]].astype(np.float32)
    x /= 255
    x -= data["mean"].reshape(1, 3, 1, 1)
    x /= data["std"].reshape(1, 3, 1, 1)
    y = mask[data["target"][ids]].astype(np.float32) / 255 if mask is not None else None
    return x, data["words"][ids], y


def save(model, path):
    partial = path.with_suffix(".tmp.npz")
    np.savez(partial, **model.weights())
    partial.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("framework", choices=["jittor", "torch"])
    p.add_argument("stage", choices=["base", "train", "tuned"])
    p.add_argument("--size", type=int, choices=[224, 448], default=448)
    p.add_argument("--train", type=int, default=16994)
    p.add_argument("--val", type=int, default=1500)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--run", default="full")
    p.add_argument("--limit", type=int, help="First N training objects or validation expressions")
    p.add_argument(
        "--snapshot",
        type=int,
        default=500,
        help="Save latest weights every N steps, 0 disables it",
    )
    args = p.parse_args()
    if (
        min(args.batch, args.threads, args.lr, args.limit or 1) <= 0
        or args.limit == 0
        or args.snapshot < 0
    ):
        p.error("invalid batch, threads, lr, limit or snapshot")
    if not args.run.replace("-", "").replace("_", "").isalnum():
        p.error("use a plain run name")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    train = args.stage == "train"
    which, n = ("train", args.train) if train else ("val", args.val)
    folder = SCALE / f"{args.size}-{which}-{n}"
    info, data, images, mask = inputs(folder)
    total = info["examples"] if args.limit is None else args.limit
    assert 0 < total <= info["examples"] and info["size"] == args.size
    run = SCALE / args.run / args.framework
    dest = run / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "profile.json").unlink(missing_ok=True)
    model = (Reference if args.framework == "torch" else Port)(args, "all" if train else "none")
    count = sum(math.prod(v.shape) for v in model.trainable.values())
    trained = None
    if args.stage == "tuned":
        path = run / "train" / "trained.npz"
        training = read(run / "train" / "profile.json")
        trained = digest(path)
        assert training["args"]["size"] == args.size and trained == training["file_sha256"]
        with np.load(path) as weights:
            assert sum(weights[k].size for k in weights.files) == training["trainable"]
            model.load(weights)
    file = dest / ("trained.npz" if train else "logits.npy")
    if not train:
        dim = args.size // 14 * 4
        logits = np.lib.format.open_memmap(
            file, mode="w+", dtype=np.float32, shape=(total, 1, dim, dim)
        )
    print(
        args.stage, args.framework, vars(args), total, "examples", count, "trainable", flush=True
    )
    start = time.monotonic()
    timings = []
    with (dest / "steps.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "offset", "n", "seconds", "bce"])
        for index, offset in enumerate(range(0, total, args.batch), 1):
            tick = time.monotonic()
            end = min(total, offset + args.batch)
            ids = np.arange(offset, end)
            # Test only: trim repeated filler after prediction. Loss never includes padding.
            if not train and len(ids) < args.batch:
                ids = np.pad(ids, (0, args.batch - len(ids)), mode="edge")
            x, words, y = batch(data, images, mask, ids)
            loss = ""
            if train:
                loss, grads = model.step(x, words, y, index)
                if not np.isfinite(loss):
                    raise ValueError("nonfinite loss")
                if index == 1:
                    np.savez(dest / "gradient.npz", **grads)
            else:
                z = model.predict(x, words)
                assert np.isfinite(z).all()
                logits[offset:end] = z[: end - offset]
            seconds = time.monotonic() - tick
            timings.append(seconds)
            writer.writerow([index, offset, end - offset, round(seconds, 6), loss])
            f.flush()
            if index <= 5 or index % 50 == 0 or end == total:
                print(
                    index,
                    end,
                    "/",
                    total,
                    "BCE",
                    loss,
                    round(seconds, 4),
                    "s/batch",
                    round(time.monotonic() - start, 1),
                    "s elapsed",
                    flush=True,
                )
            if train and args.snapshot and index % args.snapshot == 0 and end < total:
                save(model, dest / "latest.npz")
                dump(
                    dest / "latest.json",
                    {"step": index, "examples": end, "sha256": digest(dest / "latest.npz")},
                )
    if train:
        save(model, file)
    else:
        logits.flush()
    elapsed = time.monotonic() - start
    profile = {
        "args": vars(args),
        "version": model.version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "data": info,
        "trainable": count,
        "steps": len(timings),
        "examples": total,
        "images": len(np.unique(data["image_id"][:total])),
        "objects": len(np.unique(data["ref"][:total])),
        "seconds": elapsed,
        "median_s": float(np.median(timings[2:] or timings)),
        "steps_sha256": digest(dest / "steps.csv"),
        "file_sha256": digest(file),
        "trained_sha256": trained,
    }
    dump(dest / "profile.json", profile)
    print(
        "completed",
        total,
        "examples",
        profile["images"],
        "images",
        round(elapsed, 2),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    main()
