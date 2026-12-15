"""Score the reset experiment at the original image size. Verify published counts offline."""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from paths import ROOT, dump, read
from reset_check import EPOCHS, N_IMAGES, OUT, REPORT, fingerprint, schedule, table

ENGINES = ("torch", "jittor")
STAGES = ("before", "after")
SPLITS = ("train", "val")


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def score(projector=False):
    import torch

    from evaluate import probs

    torch.set_num_threads(2)
    meta = read(OUT / "manifest.json")
    run_dir = OUT / "projector" if projector else OUT
    report = REPORT / "projector" if projector else REPORT
    if projector:
        with np.load(OUT / "init.npz") as z:
            initial = {k: z[k] for k in z.files if k.startswith("proj.txt.")}
        meta = {**meta, "init": fingerprint(initial), "reset_tensors": 2}
    report.mkdir(exist_ok=True, parents=True)
    dump(report / "manifest.json", meta)
    logits = {}
    for eng in ENGINES:
        for name in ("before.csv", "after.csv", "train.csv", "profile.json"):
            shutil.copyfile(run_dir / eng / name, report / f"{eng}_{name}")
        with np.load(run_dir / eng / "trained.npz") as z:
            assert (
                fingerprint(dict(z)) == read(run_dir / eng / "profile.json")["updated"]
            )
        for phase in STAGES:
            with np.load(run_dir / eng / (phase + ".npz")) as z:
                logits[eng + "_" + phase] = dict(z)
    records, gallery = [], {}
    for r in meta["rows"]:
        key = r["key"]
        with np.load(OUT / (key + ".npz")) as z:
            assert fingerprint(dict(z)) == r["sha256"]
            gt, inv = z["gt"].astype(bool), z["inv"]
        rec = {
            "key": key,
            "split": r["split"],
            "image": r["image"],
            "target": int(gt.sum()),
        }
        mask = {}
        for name, arrays in logits.items():
            pred = probs(arrays[key], 224, inv, gt.shape) > 0.35
            mask[name] = pred
            rec[name + "_I"] = int((pred & gt).sum())
            rec[name + "_U"] = int((pred | gt).sum())
        for phase in STAGES:
            rec[phase + "_xor"] = int(
                (mask["torch_" + phase] ^ mask["jittor_" + phase]).sum()
            )
        records.append(rec)
        gallery[key] = dict(gt=gt, **mask)
    table(report / "overlap.csv", records)
    stats = summarize(report)
    dump(report / "summary.json", stats)
    illustrate(gallery, meta, stats, report)
    return stats


def summarize(root):
    meta = read(root / "manifest.json")
    examples = meta["rows"]
    ids = {r["key"]: r for r in examples}
    assert len(ids) == len(examples) == 4 * N_IMAGES
    assert meta["order"] == schedule(examples)
    assert meta["reset_tensors"] in (2, 600)
    bysplit = {}
    for s in SPLITS:
        group = [r for r in examples if r["split"] == s]
        bysplit[s] = {r["image"] for r in group}
        assert len(bysplit[s]) == N_IMAGES
        for image in bysplit[s]:
            assert len({r["ann"] for r in group if r["image"] == image}) == 2
    assert not bysplit["train"] & bysplit["val"]
    scores = rows(root / "overlap.csv")
    assert [r["key"] for r in scores] == list(ids)
    for r in scores:
        assert (ids[r["key"]]["split"], ids[r["key"]]["image"]) == (
            r["split"],
            int(r["image"]),
        )
        for eng in ENGINES:
            for stage in STAGES:
                k = eng + "_" + stage
                assert 0 <= int(r[k + "_I"]) <= int(r["target"]) <= int(r[k + "_U"])
                assert int(r["target"]) > 0
        for stage in STAGES:
            areas = [
                int(r[f"{eng}_{stage}_U"])
                + int(r[f"{eng}_{stage}_I"])
                - int(r["target"])
                for eng in ENGINES
            ]
            delta = int(r[stage + "_xor"])
            assert abs(areas[0] - areas[1]) <= delta <= sum(areas)
            assert (sum(areas) - delta) % 2 == 0
    result, losses = {}, {}
    for eng in ENGINES:
        profile = read(root / (eng + "_profile.json"))
        assert profile["framework"] == eng
        assert len(bytes.fromhex(profile["updated"])) == 32
        assert profile["updated"] != profile["init"]
        limit = 2305 * 513 if meta["reset_tensors"] == 2 else 25518129
        assert profile["init"] == meta["init"] and 0 < profile["changed"] <= limit
        assert (profile["batch"], profile["size"], profile["seed"], profile["lr"]) == (
            1,
            224,
            2026,
            1e-4,
        )
        rec = rows(root / (eng + "_train.csv"))
        assert len(rec) == len(meta["order"])
        for i, (r, j) in enumerate(zip(rec, meta["order"], strict=True)):
            assert (int(r["step"]), int(r["epoch"]), r["key"]) == (
                i + 1,
                i // (2 * N_IMAGES) + 1,
                examples[j]["key"],
            )
        x = np.array([float(r["bce"]) for r in rec])
        assert np.isfinite(x).all() and (x >= 0).all()
        losses[eng] = x
        res = {"epoch_bce": x.reshape(EPOCHS, -1).mean(1).tolist()}
        for phase in STAGES:
            k = eng + "_" + phase
            for split in SPLITS:
                a = [
                    int(r[k + "_I"]) / int(r[k + "_U"])
                    for r in scores
                    if r["split"] == split
                ]
                res[split + "_" + phase + "_miou_pct"] = float(np.mean(a) * 100)
                counts = [
                    int(r[k + "_U"]) + int(r[k + "_I"]) - int(r["target"])
                    for r in scores
                    if r["split"] == split
                ]
                assert min(counts) >= 0
                res[split + "_" + phase + "_empty"] = counts.count(0)
        for op in ("before", "after", "train"):
            log = rows(root / f"{eng}_{op}.csv")
            if op != "train":
                assert [r["key"] for r in log] == list(ids)
            sec = np.array([float(r["seconds"]) for r in log])
            assert (sec > 0).all() and np.isfinite(sec).all()
            if op == "after":
                continue
            window = sec[3:53]
            assert len(window) == 50
            res[op + "_seconds"] = {
                "first": float(sec[0]),
                "median50": float(np.median(window)),
                "sum50": float(window.sum()),
                "all": float(sec.sum()),
            }
        result[eng] = res
    gap = np.abs(losses["torch"] - losses["jittor"])
    result["bce_abs_gap"] = {"mean": float(gap.mean()), "max": float(gap.max())}
    return result


def illustrate(gallery, meta, stats, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # Every epoch covers exactly the same 32 queries, in a fresh deterministic order.
    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    for eng, label, fmt, color, width in [
        ("torch", "PyTorch", "o-", "#c9531a", 3.7),
        ("jittor", "Jittor", "s--", "#0066a1", 2),
    ]:
        ax.plot(
            range(1, 1 + EPOCHS),
            stats[eng]["epoch_bce"],
            fmt,
            color=color,
            lw=width,
            ms=7,
            mfc="none",
            label=label,
        )
    ax.set(
        xlabel="Training epoch (32 updates each)",
        ylabel="Mean BCE per batch",
        xticks=range(1, 1 + EPOCHS),
        ylim=(0, None),
        title="Fresh sentence-to-kernel projection only"
        if meta["reset_tensors"] == 2
        else "Fresh adapters and segmentation head",
    )
    ax.legend()
    fig.savefig(report / "epochs.png", dpi=160)
    plt.close(fig)
    # Fixed order, no best-case search. Do not redistribute the source photos.
    cols = ["gt", "torch_before", "jittor_before", "torch_after", "jittor_after"]
    names = [
        "Ground truth",
        "PyTorch start",
        "Jittor start",
        "PyTorch end",
        "Jittor end",
    ]
    fig, axes = plt.subplots(4, 5, figsize=(12, 8), layout="constrained")
    for i, idx in enumerate([0, 1, N_IMAGES * 2, N_IMAGES * 2 + 1]):
        r = meta["rows"][idx]
        for j, k in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(
                gallery[r["key"]][k],
                vmin=0,
                vmax=1,
                interpolation="nearest",
                cmap=ListedColormap(["#eff4f8", "#173b60" if j == 0 else "#087d71"]),
            )
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(names[j])
            if j == 0:
                ax.set_ylabel(r["key"])
    fig.savefig(report / "masks.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so evidence checks remain enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--score", action="store_true", help="use both raw outputs and ground truth"
    )
    p.add_argument("--folder", type=Path, default=ROOT / "results/reset")
    args = p.parse_args()
    if args.score:
        print(score())
        print(score(projector=True))
    else:
        base = read(args.folder / "manifest.json")
        assert base["reset_tensors"] == 600
        for root in (args.folder, args.folder / "projector"):
            current = read(root / "manifest.json")
            for field in ["rows", "order", "ckpt_sha256", "pos"]:
                assert base[field] == current[field]
            if root != args.folder:
                assert current["reset_tensors"] == 2 and current["init"] != base["init"]
            assert summarize(root) == read(root / "summary.json")
        print(
            "PASS: reset inputs, order, per-query counts, losses and timing summaries."
        )
