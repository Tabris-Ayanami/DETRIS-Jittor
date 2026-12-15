"""Paired RefCOCO reset diagnostic and sequential CPU timing. See docs/reset.md."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

from paths import ASSETS, UPSTREAM, WORK, digest, dump, read, selected
from run import Port, Reference, peak_mib

OUT = WORK / "reset"
SEED, SIZE, N_IMAGES, EPOCHS = 2026, 224, 16, 4
LR = 1e-4
REPORT = OUT / "evidence"


def task(k):
    return ".adapter." in k or k.startswith(("neck.", "decoder.", "proj."))


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fingerprint(data):
    h = hashlib.sha256()
    for k in sorted(data):
        arr = np.ascontiguousarray(data[k])
        h.update(k.encode() + str(arr.dtype).encode() + str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def schedule(rows):
    idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    assert len(idx) == 2 * N_IMAGES
    # Fixed PCG64 permutations. These indices are also serialized for both runtimes.
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.permutation(idx) for _ in range(EPOCHS)]).tolist()


def prepare():
    import cv2
    import torch
    from pycocotools import mask as coco

    import reference
    from inputs import encode, image_input
    from prepare import image_file, paired, source

    source()
    sys.path.insert(0, str(UPSTREAM))
    from utils.simple_tokenizer import SimpleTokenizer

    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    # No checkpoint read by build(). Replace both the learned tensors and BN buffers.
    model = reference.build()
    init = {
        k: v.numpy()
        for k, v in model.state_dict().items()
        if task(k) and not k.endswith(".num_batches_tracked")
    }
    assert sum(v.size for k, v in init.items() if selected(k, "all")) == 25518129
    with np.load(ASSETS / "weights.npz") as full:
        assert set(init) == {k for k in full.files if task(k)}
        assert all(
            full[k].shape == v.shape and np.isfinite(v).all() for k, v in init.items()
        )
    for k, v in init.items():
        if k.endswith("running_mean"):
            assert np.all(v == 0)
        if k.endswith("running_var"):
            assert np.all(v == 1)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(OUT / "init.npz", **init)
    enc, rows = SimpleTokenizer(), []
    for split in ("train", "val"):
        for pair in paired(split, N_IMAGES):
            path = image_file(pair)
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            x, mat, inv = image_input(rgb, SIZE)
            for r in pair:
                ann, sent = json.loads(r["raw_anns"]), r["sentences"][0]
                assert ann["image_id"] == r["image_id"] and ann["id"] == r["ann_id"]
                mask = coco.decode(
                    coco.merge(coco.frPyObjects(ann["segmentation"], h, w))
                )
                target = cv2.warpAffine(
                    mask * 255, mat, (SIZE, SIZE), flags=cv2.INTER_LINEAR
                )
                m = SIZE // 14 * 4
                target = cv2.resize(target, (m, m), interpolation=cv2.INTER_NEAREST)
                key = f"{split}_{r['ref_id']}"
                arrays = {
                    "x": x[None],
                    "ids": encode(sent["sent"], enc)[None],
                    "gt": mask,
                    "mask": target[None, None].astype(np.float32) / 255,
                    "inv": inv,
                }
                np.savez(OUT / (key + ".npz"), **arrays)
                rows.append(
                    {
                        "key": key,
                        "split": split,
                        "image": r["image_id"],
                        "ref": r["ref_id"],
                        "ann": r["ann_id"],
                        "sid": sent["sent_id"],
                        "sha256": fingerprint(arrays),
                    }
                )
    assert len({r["image"] for r in rows}) == 2 * N_IMAGES
    manifest = {
        "rows": rows,
        "order": schedule(rows),
        "init": fingerprint(init),
        "reset_tensors": len(init),
        "ckpt_sha256": digest(ASSETS / "weights.npz"),
        "pos": digest(WORK / "224/position.npz"),
    }
    dump(OUT / "manifest.json", manifest)
    print(
        "Initial state",
        manifest["init"],
        len(rows),
        "examples",
        len(manifest["order"]),
        "steps",
    )


def apply_init(engine, framework, init):
    trainable = set(engine.trainable)
    assert trainable == {k for k in init if selected(k, "all")}
    if framework == "jittor":
        assert {k for k in engine.net.w if task(k)} == set(init) or set(init) == {
            "proj.txt.weight",
            "proj.txt.bias",
        }
        for k, v in init.items():
            w = engine.net.w[k]
            w.assign(engine.jt.array(v))
            if k in trainable:
                w.start_grad()
            else:
                w.stop_grad()
        engine.jt.sync_all(True)
        values = {k: engine.net.w[k].numpy() for k in init}
    else:
        state = engine.net.state_dict()
        for k, v in state.items():
            if len(init) > 2 and task(k) and k.endswith(".num_batches_tracked"):
                v.zero_()  # no running-statistic updates, as in the Jittor graph
        for k, v in init.items():
            state[k].copy_(engine.t.from_numpy(v))
        values = {k: state[k].numpy() for k in init}
    assert fingerprint(values) == fingerprint(init)
    assert fingerprint(engine.weights()) == fingerprint({k: init[k] for k in trainable})


def run(framework, projector=False):
    meta = read(OUT / "manifest.json")
    assert meta["ckpt_sha256"] == digest(ASSETS / "weights.npz")
    assert meta["pos"] == digest(WORK / "224/position.npz")
    rows, data = meta["rows"], []
    for r in rows:
        with np.load(OUT / (r["key"] + ".npz")) as f:
            arr = dict(f)
        assert fingerprint(arr) == r["sha256"]
        data.append((arr["x"], arr["ids"], arr["mask"]))
    args = argparse.Namespace(threads=8, lr=LR, seed=SEED, size=SIZE)
    engine = (Port if framework == "jittor" else Reference)(
        args, "projector" if projector else "all"
    )
    with np.load(OUT / "init.npz") as f:
        init = dict(f)
    assert fingerprint(init) == meta["init"]
    if projector:
        init = {k: v for k, v in init.items() if k.startswith("proj.txt.")}
        assert len(init) == 2
        meta = {**meta, "init": fingerprint(init), "reset_tensors": 2}
    apply_init(engine, framework, init)
    initial = {k: init[k] for k in engine.trainable}
    out = (OUT / "projector" if projector else OUT) / framework
    out.mkdir(parents=True, exist_ok=True)
    print(framework, "verified reset", len(init), meta["init"], flush=True)

    def predict(phase):
        if framework == "torch":
            engine.net.training = False
        logits, log = {}, []
        for r, (x, ids, _) in zip(rows, data, strict=True):
            t = time.perf_counter()
            y = engine.predict(x, ids)
            sec = time.perf_counter() - t
            assert np.isfinite(y).all()
            logits[r["key"]] = y.copy()
            log.append({"key": r["key"], "seconds": sec})
            if len(log) % 16 == 0:
                print(phase, len(log), sec, flush=True)
        table(out / (phase + ".csv"), log)
        np.savez(out / (phase + ".npz"), **logits)
        return peak_mib()

    peak0 = predict("before")
    if framework == "torch":
        engine.net.training = True
    records = []
    assert schedule(rows) == meta["order"]
    for i, idx in enumerate(meta["order"], 1):
        t = time.perf_counter()
        loss, _ = engine.step(*data[idx], i)
        sec = time.perf_counter() - t
        assert np.isfinite(loss)
        records.append(
            {
                "step": i,
                "epoch": (i - 1) // (2 * N_IMAGES) + 1,
                "key": rows[idx]["key"],
                "bce": loss,
                "seconds": sec,
            }
        )
        if i % 8 == 0 or i == 1:
            table(out / "train.csv", records)
            print(framework, i, loss, sec, flush=True)
    peak1 = peak_mib()
    end = engine.weights()
    changed = sum(int(np.count_nonzero(end[k] != v)) for k, v in initial.items())
    assert changed > 0 and all(np.isfinite(val).all() for val in end.values())
    np.savez(out / "trained.npz", **end)
    predict("after")
    profile = {
        "framework": framework,
        "version": engine.version,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "batch": 1,
        "lr": LR,
        "seed": SEED,
        "size": SIZE,
        "threads": 8,
        "cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "init": meta["init"],
        "changed": changed,
        "updated": fingerprint(end),
        "process_mib_before": peak0,
        "process_mib_train": peak1,
    }
    dump(out / "profile.json", profile)
    print(profile)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so initialization checks remain enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "jittor", "torch"])
    p.add_argument(
        "--projector", action="store_true", help="reset and train only proj.txt"
    )
    options = p.parse_args()
    act = options.action
    if act == "prepare":
        prepare()
    else:
        run(act, options.projector)
