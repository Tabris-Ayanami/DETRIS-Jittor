"""Train or test one backend per process. Both consume identical image/token arrays."""

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

from paths import WORK, digest, dump, read

# Selected tensors, not flattened together: a large gradient cannot hide a small layer.
PROBES = (
    "txt_backbone.transformer.resblocks.1.adapter.D_fc2.weight",
    "dinov2.blocks.1.adapter.dense_branch3.1.conv.weight",
    "dinov2.blocks.11.adapter.cross.image_proj.weight",
    "dinov2.blocks.11.adapter.D_fc2.weight",
    "neck.aggr.0.weight",
    "decoder.layers.2.ffn.4.weight",
    "proj.vis.4.weight",
    "proj.txt.weight",
)


class Reference:
    def __init__(self, args, mode):
        import torch

        import reference

        self.t = torch
        self.version = torch.__version__
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        self.net = reference.load(mode)
        self.device = "cuda" if getattr(args, "cuda", False) else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self.net.cuda()
        self.trainable = {k: v for k, v in self.net.named_parameters() if v.requires_grad}
        if mode != "none":
            # Select the author's training loss without enabling dropout or batch statistics.
            self.net.training = True
            self.optim = torch.optim.Adam(
                list(self.trainable.values()), lr=args.lr, foreach=False
            )

    def step(self, x, ids, mask, index):
        t = self.t
        self.optim.zero_grad(set_to_none=True)
        _, _, loss = self.net(
            t.from_numpy(x).to(self.device),
            t.from_numpy(ids).long().to(self.device),
            t.from_numpy(mask).to(self.device),
        )
        loss.backward()
        grads = {
            k: v.grad.detach().cpu().numpy().copy()
            for k, v in self.trainable.items()
            if index == 1 and k in PROBES
        }
        self.optim.step()
        return float(loss.detach()), grads

    def predict(self, x, ids):
        with self.t.no_grad():
            return (
                self.net(
                    self.t.from_numpy(x).to(self.device),
                    self.t.from_numpy(ids).long().to(self.device),
                )
                .cpu()
                .numpy()
            )

    def load(self, arrays):
        state = self.net.state_dict()
        for k in arrays.files:
            state[k].copy_(self.t.from_numpy(arrays[k]))

    def weights(self):
        return {k: v.detach().cpu().numpy() for k, v in self.trainable.items()}


class Port:
    def __init__(self, args, mode):
        import jittor as jt

        from detris_jt import DETRIS

        jt.flags.use_cuda = int(getattr(args, "cuda", False))
        jt.set_global_seed(args.seed)
        self.jt = jt
        self.version = jt.__version__
        self.net = DETRIS(args.size, mode)
        self.trainable = self.net.learn
        if mode != "none":
            self.optim = jt.optim.Adam(list(self.trainable.values()), lr=args.lr)
        jt.sync_all(True)

    def step(self, x, ids, mask, index):
        jt = self.jt
        y = self.net(jt.array(x).stop_grad(), jt.array(ids).stop_grad())
        loss = jt.nn.binary_cross_entropy_with_logits(y, jt.array(mask).stop_grad())
        self.optim.backward(loss)
        pg = self.optim.param_groups[0]
        # Jittor 1.3.11 puts epsilon beside sqrt(v); torch puts it beside sqrt(v_hat).
        pg["eps"] = 1e-8 * math.sqrt(1 - 0.999**index)
        grads = {
            k: g.numpy().copy()
            for k, g in zip(self.trainable, pg["grads"])
            if index == 1 and k in PROBES
        }
        value = loss.item()
        self.optim.step()
        jt.sync_all(True)
        return float(value), grads

    def predict(self, x, ids):
        jt = self.jt
        with jt.no_grad():
            y = self.net(jt.array(x).stop_grad(), jt.array(ids).stop_grad())
            a = y.numpy()
            jt.sync_all(True)
            return a

    def load(self, arrays):
        for k in arrays.files:
            self.net.w[k].assign(self.jt.array(arrays[k])).stop_grad()
        self.jt.sync_all(True)

    def weights(self):
        return {k: v.numpy() for k, v in self.trainable.items()}


def peak_mib():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("framework", choices=["torch", "jittor"])
    p.add_argument("action", choices=["train", "test"])
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--mode", choices=["all", "adapters", "last"], default="all")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--tuned", action="store_true", help="test this backend's saved weights")
    p.add_argument("--limit", type=int, help="truncate to N examples for a smoke test")
    p.add_argument("--run", default="experiment", help="separate run directory")
    args = p.parse_args()
    if args.epochs < 1 or args.lr <= 0 or (args.limit is not None and args.limit < 1):
        p.error("epochs, lr and limit must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    train = args.action == "train"
    if train and args.tuned:
        p.error("Use --tuned only for test")
    folder = WORK / str(args.size)
    out = folder / args.run / args.framework
    stage = "train" if train else ("tuned" if args.tuned else "base")
    dest = out / stage
    dest.mkdir(exist_ok=True, parents=True)
    # A stopped rerun must not appear complete using a previous profile.
    (dest / "profile.json").unlink(missing_ok=True)
    manifest = WORK / "manifest.json"
    data = [r for r in read(manifest) if r["split"] == ("train" if train else "val")][
        : args.limit
    ]
    assert data
    samples = {}
    for r in data:
        with np.load(folder / (r["key"] + ".npz")) as a:
            samples[r["key"]] = (a["img"], a["word"], a["target"])
    backend = (Reference if args.framework == "torch" else Port)(
        args, args.mode if train else "none"
    )
    count = sum(math.prod(v.shape) for v in backend.trainable.values())
    if args.tuned:
        info = read(out / "train" / "profile.json")
        assert info["manifest"] == digest(manifest)
        with np.load(out / "train" / "trained.npz") as weights:
            assert sum(weights[k].size for k in weights.files) == info["trainable"]
            backend.load(weights)
    print(stage, args.framework, args.size, len(data), "trainable", count, flush=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    with (dest / "steps.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, 1 + (args.epochs if train else 1)):
            for i in rng.permutation(len(data)) if train else range(len(data)):
                key = data[i]["key"]
                x, ids, mask = samples[key]
                index = len(rows) + 1
                row = {"step": index, "epoch": epoch, "key": key}
                start = time.perf_counter()
                if train:
                    loss, grads = backend.step(x, ids, mask, index)
                    row["bce"] = loss
                else:
                    logits = backend.predict(x, ids)
                row["seconds"] = time.perf_counter() - start
                if train and index == 1:
                    np.savez(dest / "gradient.npz", **grads)
                if not train:
                    assert np.isfinite(logits).all()
                    np.save(dest / (key + ".npy"), logits)
                line = json.dumps(row, allow_nan=False)
                rows.append(row)
                print(line, flush=True)
                print(line, file=log, flush=True)
    if train:
        np.savez(dest / "trained.npz", **backend.weights())
    warm = [r["seconds"] for r in rows[2:]]
    profile = {
        "args": vars(args),
        "version": backend.version,
        "os": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "manifest": digest(manifest),
        "trainable": count,
        "steps": len(rows),
        "peak_process_mib": peak_mib(),
        "first_seconds": rows[0]["seconds"],
        "median_seconds_after_2": float(np.median(warm)) if warm else None,
        "samples_per_second_after_2": len(warm) / sum(warm) if warm else None,
    }
    dump(dest / "profile.json", profile)
    print(profile)


if __name__ == "__main__":
    main()
