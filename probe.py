"""Inference-only sensitivity at 224. Zero each adapter's final affine map in memory."""

import argparse
import os

import numpy as np

from paths import WORK, digest, dump, read
from run import Port, Reference

CASES = {"no_ta": ("txt_backbone",), "no_da": ("dinov2",), "neither": ("txt_backbone", "dinov2")}


def change(net, backend, initial, names, key, disabled):
    for name in names:
        src = initial[name]
        block = name.split(".")[0]
        new = np.zeros_like(src) if block in disabled else src
        if key == "torch":
            net.state_dict()[name].copy_(backend.t.from_numpy(new))
        else:
            net.w[name].assign(backend.jt.array(new)).stop_grad()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("framework", choices=["torch", "jittor"])
    p.add_argument("--threads", type=int, default=8)
    p.set_defaults(seed=2026, size=224)
    args = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    backend = (Reference if args.framework == "torch" else Port)(args, "none")
    net = backend.net
    folder = WORK / "224"
    dest = folder / "probe" / args.framework
    dest.mkdir(exist_ok=True, parents=True)
    completion = dest / "index.json"
    completion.unlink(missing_ok=True)
    manifest = WORK / "manifest.json"
    val = [s["key"] for s in read(manifest) if s["split"] == "val"]
    with np.load(WORK / "assets" / "weights.npz") as arrays:
        names = sorted(k for k in arrays.files if ".adapter.D_fc2." in k)
        assert len(names) == 2 * 6 * 2  # two streams, six adapters, weight and bias
        initial = {k: arrays[k] for k in names}
    for tag, disabled in CASES.items():
        change(net, backend, initial, names, args.framework, disabled)
        preds = {}
        for k in val:
            with np.load(folder / (k + ".npz")) as a:
                preds[k] = backend.predict(a["img"], a["word"])
        np.savez_compressed(dest / (tag + ".npz"), **preds)
        print(args.framework, tag, len(preds), "predictions", flush=True)
    # Restore both sets of parameters and demand the original output as a control.
    change(net, backend, initial, names, args.framework, ())
    with np.load(folder / (val[0] + ".npz")) as a:
        z = backend.predict(a["img"], a["word"])
    before = np.load(folder / "experiment" / args.framework / "base" / (val[0] + ".npy"))
    err = float(np.linalg.norm(before - z) / np.linalg.norm(before))
    assert err < 1e-4
    dump(
        completion,
        {
            "manifest": digest(manifest),
            "parameters": names,
            "restored_rel_l2": err,
            "restored_key": val[0],
        },
    )
    print("Restoration relative L2", err)


if __name__ == "__main__":
    main()
