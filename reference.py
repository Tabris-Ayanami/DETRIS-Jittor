"""Instantiate the author's unmodified modules from a complete DETRIS-B checkpoint.

The original constructor reads two additional pretraining files that are overwritten by
the full checkpoint. Rebuild only that constructor, then use DETRIS.forward verbatim.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from paths import ASSETS, UPSTREAM, WORK, digest, read, selected

os.environ["XFORMERS_DISABLED"] = "1"
sys.path.insert(0, str(UPSTREAM))
from model.clip import CLIP
from model.dinov2.models.vision_transformer import vit_base
from model.fusion import Fusion
from model.layers import Decoder, Neck, Projector
from model.segmenter import DETRIS


def build():
    """Construct all modules without reading any trained weights."""
    layers = list(range(1, 12, 2))
    net = DETRIS.__new__(DETRIS)
    nn.Module.__init__(net)
    # The unused CLIP visual encoder is immediately deleted, as in clip.build_model.
    net.txt_backbone = CLIP(512, 448, 0, 768, 16, 77, 17, 49408, 512, 8, 12, layers, 64)
    del net.txt_backbone.visual
    net.fusion = Fusion(d_model=128, nhead=8, dino_layers=12, output_dinov2=[4, 8])
    net.dinov2 = vit_base(
        patch_size=14,
        num_register_tokens=4,
        img_size=526,
        init_values=1.0,
        block_chunks=0,
        add_adapter_layer=layers,
        visual_adapter_dim=128,
    )
    net.neck = Neck([768] * 3, [256, 512, 1024], [1] * 3)
    net.decoder = Decoder(3, 512, 8, 512, 0.1, False)
    net.proj = Projector(512, 256, 3)
    return net


def load(mode="none"):
    ckpt = ASSETS / "base_refcoco.pth"
    if digest(ckpt) != "f52c5b00b713281c7c894d17003bd641b11e2a9a993f41e44a4a06ad2ca431d5":
        raise ValueError("Unexpected checkpoint SHA-256")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    state = {k.removeprefix("module."): t for k, t in state.items()}
    net = build()
    net.load_state_dict(state, strict=True)
    net.eval()
    # Freeze BatchNorm moments and all dropout for deterministic gradient comparisons.
    for k, v in net.named_parameters():
        v.requires_grad_(selected(k, mode))
    return net


def observe(net, buf):
    blocks = net.dinov2.blocks
    targets = {
        "text_adapter": net.txt_backbone.transformer.resblocks[1].adapter,
        "words": net.txt_backbone.ln_final,
        "aligner": blocks[1].adapter,
        "block4": blocks[4],
        "block8": blocks[8],
        "last": blocks[11].adapter,
        "final": net.dinov2.norm,
        "neck": net.neck,
        "decoder": net.decoder,
    }

    def hook(k):
        def capture(m, args, x):
            buf[k] = x.detach().numpy().copy()

        return capture

    return [m.register_forward_hook(hook(k)) for k, m in targets.items()]


@torch.no_grad()
def export(sizes):
    torch.set_num_threads(8)
    net = load()
    state = {
        k: v.numpy()
        for k, v in net.state_dict().items()
        if not k.endswith(".num_batches_tracked")
    }
    np.savez(ASSETS / "weights.npz", **state)
    print(
        "Strict load:",
        len(net.state_dict()),
        "entries. Parameters:",
        sum(v.numel() for v in net.parameters()),
    )
    trace = {}
    observe(net, trace)
    first = read(WORK / "manifest.json")[0]["key"]
    for size in sizes:
        folder = WORK / str(size)
        # Frozen bicubic position interpolation with the original DINOv2 +0.1 scale.
        dummy = torch.empty(1, 1 + (size // 14) ** 2, 768)
        pos = net.dinov2.interpolate_pos_encoding(dummy, size, size)
        np.savez(
            folder / "position.npz",
            dino=pos.numpy(),
            text=net.decoder.pos1d(512, 17).transpose(0, 1).numpy(),
            image=net.decoder.pos2d(512, size // 14, size // 14).transpose(0, 1).numpy(),
        )
        batch = np.load(folder / (first + ".npz"))
        t0 = time.perf_counter()
        out = net(torch.from_numpy(batch["img"]), torch.from_numpy(batch["word"]).long())
        np.savez(folder / "torch_trace.npz", logits=out.numpy(), **trace)
        print(
            "torch",
            size,
            tuple(out.shape),
            out.min().item(),
            out.max().item(),
            round(time.perf_counter() - t0, 3),
            "s",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[224, 448])
    export(parser.parse_args().sizes)
