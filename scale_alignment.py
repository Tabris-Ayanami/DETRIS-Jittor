"""Audit loss traces and checkpoint deltas without including model weights in Git."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from paths import ASSETS, WORK, digest, dump, read, selected


def summarize(folder):
    curves = {}
    result = {}
    for fw in ("torch", "jittor"):
        path = folder / f"{fw}_train_steps.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        y = np.array([float(r["bce"]) for r in rows])
        n = np.array([int(r["n"]) for r in rows])
        curves[fw] = y
        result[fw] = {
            "steps": len(y),
            "examples": int(n.sum()),
            "mean_bce": float(np.average(y, weights=n)),
            "min_bce": float(y.min()),
            "max_bce": float(y.max()),
            "first_1000_mean": float(y[:1000].mean()),
            "last_1000_mean": float(y[-1000:].mean()),
        }
    if len(curves) == 2:
        a, b = curves.values()
        assert len(a) == len(b)
        assert digest(folder / "torch_train_ids.csv") == digest(folder / "jittor_train_ids.csv")
        diff = np.abs(a - b)
        result["abs_bce_diff"] = {
            "mean": float(diff.mean()),
            "max": float(diff.max()),
            "max_step": int(diff.argmax() + 1),
            "first_64_max": float(diff[:64].max()),
            "first_64_mean": float(diff[:64].mean()),
            "median": float(np.median(diff)),
            "p95": float(np.quantile(diff, 0.95)),
        }
    if (folder / "gpu.csv").is_file():
        memory = {}
        with (folder / "gpu.csv").open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                stage = r["stage"]
                if not (folder / (stage + "_profile.json")).is_file():
                    continue
                memory.setdefault(stage, []).append(int(r["used_mib"]))
        result["sampled_gpu_mib"] = {
            stage: {"count": len(values), "max": max(values)} for stage, values in memory.items()
        }
    return result


def changes(folder, source):
    result = {}
    deltas = {}
    with np.load(ASSETS / "weights.npz", allow_pickle=False) as initial:
        names = sorted(k for k in initial.files if selected(k, "all"))
        base = np.concatenate([initial[k].ravel() for k in names])
        for fw in ("torch", "jittor"):
            profile = folder / f"{fw}_train_profile.json"
            if not profile.exists():
                continue
            path = source / fw / "train" / "trained.npz"
            entry = read(profile)
            assert digest(path) == entry["file_sha256"]
            with np.load(path, allow_pickle=False) as trained:
                assert names == sorted(trained.files)
                final = np.concatenate([trained[k].ravel() for k in names])
                assert np.isfinite(final).all() and final.size == entry["trainable"]
            delta = final.astype(np.float64) - base
            deltas[fw] = delta
            result[fw] = {
                "tensors": len(names),
                "parameters": final.size,
                "changed": int(np.count_nonzero(delta)),
                "norm": float(np.linalg.norm(delta)),
                "max_abs": float(np.max(np.abs(delta))),
            }
    if len(deltas) == 2:
        a, b = deltas.values()
        result["cosine"] = float(a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        result["rel_l2"] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=WORK / "scale/full")
    args = p.parse_args()
    src = args.run_dir
    folder = src / "evidence"
    if (src / "gpu.csv").exists():
        shutil.copyfile(src / "gpu.csv", folder / "gpu.csv")
    metrics = summarize(folder)
    updates = changes(folder, src)
    dump(folder / "alignment.json", metrics)
    dump(folder / "updates.json", updates)
    print(metrics, updates)
