"""Check batched Jittor against independent single predictions on different images and text."""

import argparse

import numpy as np

from paths import WORK, read


def main():
    import jittor as jt

    from detris_jt import DETRIS

    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--size", type=int, default=224)
    a = p.parse_args()
    jt.flags.use_cuda = int(a.cuda)
    rows = [x for x in read(WORK / "manifest.json") if x["split"] == "val"]
    folder = WORK / str(a.size)
    x, w = [], []
    for row in (rows[0], rows[3]):
        with np.load(folder / (row["key"] + ".npz")) as z:
            x.append(z["img"])
            w.append(z["word"])
    net = DETRIS(a.size)
    with jt.no_grad():

        def predict(xs, ws):
            return net(jt.array(np.concatenate(xs)), jt.array(np.concatenate(ws))).numpy().copy()

        singles = np.concatenate([predict([i], [j]) for i, j in zip(x, w, strict=True)])
        batch = predict(x, w)
        for target, actual in zip(singles, batch, strict=True):
            rel = np.linalg.norm(actual - target) / np.linalg.norm(target)
            print("relative L2", rel, flush=True)
            assert rel < 1e-3
        print("PASS: no cross-image attention or kernel mixing", flush=True)


if __name__ == "__main__":
    main()
