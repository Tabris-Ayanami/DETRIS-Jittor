"""Run DETRIS-B from a JPEG and one or more English queries using Jittor only."""

import argparse
import sys
from pathlib import Path

import cv2
import jittor as jt
import numpy as np
from jittor import nn

from detris_jt import DETRIS
from inputs import encode, image_input
from paths import ASSETS, UPSTREAM, WORK, dump, read

sys.path.insert(0, str(UPSTREAM))
from utils.simple_tokenizer import SimpleTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path)
    p.add_argument("--text", nargs="+", help="quote each full description")
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--tuned", action="store_true")
    p.add_argument("--out", type=Path, default=WORK / "demo")
    args = p.parse_args()
    if args.image is None and args.text is None:
        rows = [r for r in read(WORK / "manifest.json") if r["split"] == "val"]
        # Prefer a concrete same-category spatial pair if present in the subset.
        chosen = next((r for r in rows if r["image_id"] == 576581), rows[0])
        args.image = ASSETS / "images" / chosen["image"]
        args.text = [r["text"] for r in rows if r["image_id"] == chosen["image_id"]]
    if not args.image or not args.text:
        p.error("Provide both --image and --text, or neither for the example pair.")
    jt.flags.use_cuda = 0
    enc = SimpleTokenizer()
    net = DETRIS(args.size)
    if args.tuned:
        path = WORK / str(args.size) / "experiment" / "jittor" / "train" / "trained.npz"
        with np.load(path) as state:
            for name in state.files:
                net.w[name].assign(jt.array(state[name])).stop_grad()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise FileNotFoundError(args.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, _, inv = image_input(rgb, args.size)
    h, w = rgb.shape[:2]
    args.out.mkdir(exist_ok=True, parents=True)
    records, previews = [], []
    with jt.no_grad():
        for i, text in enumerate(args.text, 1):
            ids = encode(text, enc)[None]
            logits = net(jt.array(x[None]).stop_grad(), jt.array(ids).stop_grad())
            # Same order as the author's evaluation path, implemented here in Jittor.
            prob = nn.interpolate(
                jt.sigmoid(logits),
                size=(args.size, args.size),
                mode="bicubic",
                align_corners=True,
            ).numpy()[0, 0]
            pred = (
                cv2.warpAffine(prob, inv, (w, h), flags=cv2.INTER_CUBIC, borderValue=0.0) > 0.35
            )
            name = f"mask_{i:02d}.png"
            if not cv2.imwrite(str(args.out / name), pred.astype(np.uint8) * 255):
                raise OSError(name)
            # Colour only the actual foreground pixels. Keep the original binary mask.
            overlay = bgr.copy()
            tint = np.array([165, 215, 0], dtype=np.float32)
            overlay[pred] = np.rint(0.48 * bgr[pred] + 0.52 * tint).astype(np.uint8)
            preview = f"overlay_{i:02d}.png"
            if not cv2.imwrite(str(args.out / preview), overlay):
                raise OSError(preview)
            if len(args.text) == 2:
                previews.append(overlay)
            np.save(args.out / f"logits_{i:02d}.npy", logits.numpy())
            row = {
                "image": args.image.name,
                "expression": text,
                "file": name,
                "overlay": preview,
                "pixels": int(pred.sum()),
                "clipped": len(enc.encode(text)) > 15,
                "size": args.size,
                "tuned": args.tuned,
            }
            print(row, flush=True)
            records.append(row)
    dump(args.out / "predictions.json", records)
    # Left-to-right order matches the two input queries and predictions.json.
    if previews and not cv2.imwrite(str(args.out / "pair.png"), np.hstack(previews)):
        raise OSError("pair.png")
    print("Masks saved in", args.out)


if __name__ == "__main__":
    main()
