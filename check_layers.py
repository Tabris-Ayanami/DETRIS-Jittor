"""Compare activations, no torch import in the Jittor environment."""

import argparse
import time

import jittor as jt
import numpy as np

from detris_jt import DETRIS
from paths import WORK, dump, read


def check(size):
    folder = WORK / str(size)
    net = DETRIS(size)
    net.trace = {}
    first = read(WORK / "manifest.json")[0]["key"]
    with np.load(folder / (first + ".npz")) as batch:
        x, ids = jt.array(batch["img"]).stop_grad(), jt.array(batch["word"]).stop_grad()
    t = time.perf_counter()
    net(x, ids)
    print("forward graph built", flush=True)
    report = {}
    with np.load(folder / "torch_trace.npz") as targets:
        for k, v in net.trace.items():
            a, b = v.numpy(), targets[k]
            assert a.shape == b.shape
            diff = np.abs(a - b)
            report[k] = {
                "shape": list(a.shape),
                "max_abs": float(diff.max()),
                "mae": float(diff.mean()),
                "rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(b)),
            }
            print(k, report[k], round(time.perf_counter() - t, 2), flush=True)
    dump(folder / "layers.json", report)
    assert max(v["rel_l2"] for v in report.values()) < 1e-3, report
    net.trace = None
    jt.sync_all(True)
    t = time.perf_counter()
    net(x, ids).sync()
    jt.sync_all(True)
    print("second forward", time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=224)
    check(p.parse_args().size)
