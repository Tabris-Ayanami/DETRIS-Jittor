"""Score saved outputs from the two independent processes, then package audit evidence.

The scorer uses the same CPU postprocessing for both sets of logits, matching
engine/engine.py::inference. No prediction is fed into the other framework.
"""

import argparse
import csv
import json
import shutil

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from paths import ASSETS, WORK, digest, dump, read
from probe import CASES

FRAMEWORKS = ("torch", "jittor")
STAGES = [(s, phase) for s in (224, 448) for phase in ("base", "tuned")]


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def probs(logits, size, inverse, shape):
    # The author's test pipeline applies sigmoid BEFORE bicubic interpolation.
    assert logits.shape == (1, 1, size // 14 * 4, size // 14 * 4)
    x = torch.from_numpy(logits).sigmoid()
    plane = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=True)[0, 0].numpy()
    return cv2.warpAffine(
        plane, inverse, tuple(shape[::-1]), flags=cv2.INTER_CUBIC, borderValue=0.0
    )


def overlap(pred, target):
    inter = int(np.logical_and(pred, target).sum())
    union = int(np.logical_or(pred, target).sum())
    return inter, union, inter / (union + 1e-6)


def pair_metrics(rows, framework):
    iou = np.array([r[framework + "_iou"] for r in rows])
    wrong = np.array([r[framework + "_other"] for r in rows])
    hit = iou > 0.5
    correctly_assigned = iou > wrong
    return {
        "miou": float(iou.mean()),
        "oiou": sum(r[framework + "_I"] for r in rows) / sum(r[framework + "_U"] for r in rows),
        "hits": int(hit.sum()),
        "pr50": float(hit.mean()),
        "pr70": float((iou > 0.7).mean()),
        "pr90": float((iou > 0.9).mean()),
        "two_hits": int(hit.reshape(-1, 2).all(1).sum()),
        "both_prefer_own": int(correctly_assigned.reshape(-1, 2).all(1).sum()),
        "swapped_miou": float(wrong.mean()),
    }


def compare_tensors(a, b):
    u, v = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    norm, norm2 = np.linalg.norm(u), np.linalg.norm(v)
    diff = u - v
    return {
        "torch_norm": float(norm),
        "jittor_norm": float(norm2),
        "cos": float(u.dot(v) / (norm * norm2)) if norm * norm2 else None,
        "rel_l2": float(np.linalg.norm(diff) / (norm + 1e-20)),
        "mae": float(np.abs(diff).mean()),
        "max_abs": float(np.abs(diff).max()),
    }


def collect(folder, dest, stage, fingerprint):
    profiles = {}
    for framework in FRAMEWORKS:
        source = folder / "experiment" / framework / stage
        profile = read(source / "profile.json")
        assert profile["manifest"] == fingerprint
        assert profile["args"]["framework"] == framework
        assert profile["args"]["size"] == int(folder.name)
        profiles[framework] = profile
        shutil.copyfile(source / "steps.jsonl", dest / f"{folder.name}_{stage}_{framework}.jsonl")
    return profiles


def training(folder, dest, fingerprint):
    profiles = collect(folder, dest, "train", fingerprint)
    a, b = profiles.values()
    assert a["trainable"] == b["trainable"] > 0
    assert all(a["args"][k] == b["args"][k] for k in ("lr", "epochs", "seed", "mode", "limit"))
    logs = [
        [
            json.loads(s)
            for s in (dest / f"{folder.name}_train_{fw}.jsonl").read_text().splitlines()
        ]
        for fw in FRAMEWORKS
    ]
    steps = []
    for u, v in zip(*logs, strict=True):
        assert (u["step"], u["key"], u["epoch"]) == (v["step"], v["key"], v["epoch"])
        steps.append(
            {
                "step": u["step"],
                "epoch": u["epoch"],
                "key": u["key"],
                "torch": u["bce"],
                "jittor": v["bce"],
                "abs_gap": abs(u["bce"] - v["bce"]),
            }
        )
    table(dest / f"{folder.name}_loss.csv", steps)
    train_dirs = [folder / "experiment" / f / "train" for f in FRAMEWORKS]
    with (
        np.load(train_dirs[0] / "gradient.npz") as t,
        np.load(train_dirs[1] / "gradient.npz") as j,
    ):
        assert set(t.files) == set(j.files) and t.files
        grads = [dict(name=k, **compare_tensors(t[k], j[k])) for k in t.files]
    table(dest / f"{folder.name}_gradients.csv", grads)
    # Compare changes relative to the checkpoint; raw parameters alone hide tiny updates.
    sums = np.zeros(4, np.float64)
    params, count, group = [], 0, {}
    with (
        np.load(ASSETS / "weights.npz") as init,
        np.load(train_dirs[0] / "trained.npz") as t,
        np.load(train_dirs[1] / "trained.npz") as j,
    ):
        assert set(t.files) == set(j.files)
        for k in sorted(t.files):
            start = init[k]
            delta = compare_tensors(t[k] - start, j[k] - start)
            x, y, cos = delta["torch_norm"], delta["jittor_norm"], delta["cos"]
            sums += [x * x, y * y, x * y * (cos or 0.0), (x * delta["rel_l2"]) ** 2]
            count += start.size
            module = k.split(".")[0]
            group[module] = group.get(module, 0) + start.size
            params.append(dict(name=k, elements=start.size, **delta))
    assert count == a["trainable"]
    table(dest / f"{folder.name}_updates.csv", params)
    epoch_means = {
        str(e): {f: float(np.mean([r[f] for r in steps if r["epoch"] == e])) for f in FRAMEWORKS}
        for e in range(1, 1 + steps[-1]["epoch"])
    }
    return {
        "profiles": profiles,
        "steps": len(steps),
        "trainable": count,
        "modules": group,
        "epochs": epoch_means,
        "max_loss_gap": max(r["abs_gap"] for r in steps),
        "mean_loss_gap": float(np.mean([r["abs_gap"] for r in steps])),
        "n_gradients": len(grads),
        "min_gradient_cos": min(r["cos"] for r in grads),
        "delta_cos": float(sums[2] / np.sqrt(sums[0] * sums[1])),
        "delta_rel_l2": float(np.sqrt(sums[3] / sums[0])),
    }


def score(size, stage, data, dest, fingerprint):
    folder = WORK / str(size)
    label = f"{size}_{stage}"
    probe = {}
    if stage in CASES:
        profiles = {}
        for fw in FRAMEWORKS:
            path = folder / "probe" / fw
            profiles[fw] = read(path / "index.json")
            assert (
                profiles[fw]["manifest"] == fingerprint and profiles[fw]["restored_rel_l2"] < 1e-4
            )
            with np.load(path / (stage + ".npz")) as datafile:
                probe[fw] = {k: datafile[k] for k in datafile.files}
    else:
        profiles = collect(folder, dest, stage, fingerprint)
        assert all(p["steps"] == len(data) for p in profiles.values())
    rows, logits, masks, gts = [], {}, {}, {}
    for i, r in enumerate(data):
        other = data[i ^ 1]
        assert r["image_id"] == other["image_id"] and r["ann"] != other["ann"]
        assert r["category"] == other["category"]
        k = r["key"]
        with np.load(folder / (k + ".npz")) as a, np.load(folder / (other["key"] + ".npz")) as b:
            gt, alt, inv = a["gt"].astype(bool), b["gt"].astype(bool), a["inv"]
        assert not np.array_equal(gt, alt)
        gts[k] = gt
        row = {"key": k, "image_id": r["image_id"], "expression": r["text"]}
        for fw in FRAMEWORKS:
            name = fw + "_" + k
            z = (
                probe[fw][k]
                if probe
                else np.load(folder / "experiment" / fw / stage / (k + ".npy"))
            )
            assert np.isfinite(z).all()
            logits[name] = z
            mask = probs(z, size, inv, gt.shape) > 0.35
            masks[name] = mask
            row[fw + "_I"], row[fw + "_U"], row[fw + "_iou"] = overlap(mask, gt)
            row[fw + "_other"] = overlap(mask, alt)[2]
        t, j = ("torch_" + k, "jittor_" + k)
        row["pixels"] = gt.size
        row["disagree"] = int((masks[t] != masks[j]).sum())
        row["logit_mae"] = float(np.abs(logits[t] - logits[j]).mean())
        row["iou_gap"] = abs(row["torch_iou"] - row["jittor_iou"])
        rows.append(row)
    table(dest / (label + ".csv"), rows)
    np.savez_compressed(dest / (label + "_logits.npz"), **logits)
    metrics = {f: pair_metrics(rows, f) for f in FRAMEWORKS}
    metrics.update(
        profiles=profiles,
        n=len(rows),
        pixels=sum(r["pixels"] for r in rows),
        disagree=sum(r["disagree"] for r in rows),
        max_iou_gap=max(r["iou_gap"] for r in rows),
        mean_logit_mae=float(np.mean([r["logit_mae"] for r in rows])),
    )
    return metrics, rows, masks, gts


def main():
    from plots import curves, examples, paired, resolution
    from report import render

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probes", action="store_true", help="also evaluate 224 px adapter interventions"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    manifest = WORK / "manifest.json"
    fingerprint, all_data = digest(manifest), read(manifest)
    val = [r for r in all_data if r["split"] == "val"]
    train = [r for r in all_data if r["split"] == "train"]
    assert not {r["image_id"] for r in train} & {r["image_id"] for r in val}
    assert len(val) % 2 == 0
    for r in all_data:
        assert digest(ASSETS / "images" / r["image"]) == r["sha256"]
    dest = WORK / "report"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(manifest, dest / "manifest.json")
    summary = {"train": {}, "validation": {}, "layers": {}}
    for size in (224, 448):
        summary["train"][str(size)] = training(WORK / str(size), dest, fingerprint)
        summary["layers"][str(size)] = read(WORK / str(size) / "layers.json")
        curves(dest, size)
    base = {}
    stages = STAGES + ([(224, name) for name in CASES] if args.probes else [])
    for size, stage in stages:
        label = f"{size}_{stage}"
        metrics, rows, masks, gts = score(size, stage, val, dest, fingerprint)
        summary["validation"][label] = metrics
        if stage == "base":
            base[size] = (rows, masks, gts)
        print(label, metrics["torch"], metrics["jittor"], "mismatch", metrics["disagree"])
        if label == "448_base":
            paired(dest, rows)
            examples(dest, rows, masks, gts, val)
    resolution(dest, base)
    dump(dest / "summary.json", summary)
    render(dest)
    for size, t in summary["train"].items():
        print(size, json.dumps({k: v for k, v in t.items() if k != "profiles"}, indent=2))
    print("Report:", dest)


if __name__ == "__main__":
    main()
