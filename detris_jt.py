"""DETRIS-B in Jittor, batched FP32 path with fixed BatchNorm statistics.

The checkpoint namespace matches the original PyTorch implementation. The forward
pass, loss, gradients and weight updates run without PyTorch. Three fixed position
tables are converted alongside the checkpoint for each supported image size.
"""

import jittor as jt
import numpy as np
from jittor import nn

from paths import ASSETS, WORK, selected

ADAPTERS = (1, 3, 5, 7, 9, 11)


class DETRIS(jt.Module):
    def __init__(self, size, mode="none"):
        self.side = size // 14
        self.w, self.learn = {}, {}
        with np.load(ASSETS / "weights.npz") as arrays:
            for name in arrays.files:
                if name in ("txt_backbone.logit_scale", "dinov2.mask_token", "dinov2.pos_embed"):
                    continue  # unused CLIP scale, mask token, pre-interpolated DINO positions
                v = jt.array(arrays[name])
                if selected(name, mode):
                    self.learn[name] = v.start_grad()
                    setattr(self, name.replace(".", "__"), v)
                else:
                    v.stop_grad()
                self.w[name] = v
        with np.load(WORK / str(size) / "position.npz") as pos:
            self.pos = {k: jt.array(pos[k]).stop_grad() for k in pos.files}
        self.causal = jt.array(np.triu(np.full((17, 17), -1e9, np.float32), 1)).stop_grad()
        z = np.linspace(-1, 1, self.side, dtype=np.float32)
        self.xy = jt.array(np.stack(np.meshgrid(z, z))[None]).stop_grad()
        self.trace = None

    def record(self, name, x):
        if self.trace is not None:
            self.trace[name] = x

    def linear(self, x, p):
        return nn.linear(x, self.w[p + ".weight"], self.w[p + ".bias"])

    def norm(self, x, p, eps=1e-5):
        return nn.layer_norm(x, (x.shape[-1],), self.w[p + ".weight"], self.w[p + ".bias"], eps)

    def conv(self, x, p, stride=1, transposed=False):
        w = self.w[p + ".weight"]
        if w.ndim == 3:  # Conv1d implemented as 1 x k for the text adapter.
            w = w.unsqueeze(2)
        if transposed:
            assert tuple(w.shape[2:]) == (1, 1) and stride == 1
            w = w.transpose(0, 1)
        pad = (0, 0) if stride > 1 else (w.shape[2] // 2, w.shape[3] // 2)
        return nn.conv2d(x, w, self.w.get(p + ".bias"), stride=stride, padding=pad)

    def cbr(self, x, p, adapter=False, transposed=False):
        conv, bn, eps = (".conv", ".bn.", 1e-3) if adapter else (".0", ".1.", 1e-5)
        y = self.conv(x, p + conv, transposed=transposed)
        gamma = self.w[p + bn + "weight"] / jt.sqrt(self.w[p + bn + "running_var"] + eps)
        shift = self.w[p + bn + "bias"] - self.w[p + bn + "running_mean"] * gamma
        return nn.relu(y * gamma.reshape(1, -1, 1, 1) + shift.reshape(1, -1, 1, 1))

    @staticmethod
    def attention(q, k, v, heads, mask=None):
        # Fold B and heads into the bmm batch. Never mix tokens between examples.
        batch = q.shape[0]
        d = q.shape[-1] // heads

        def split(t):
            if batch == 1:
                return t.reshape(-1, heads, d).permute(1, 0, 2)
            return (
                t.reshape(batch, -1, heads, d).permute(0, 2, 1, 3).reshape(batch * heads, -1, d)
            )

        q, k, v = split(q), split(k), split(v)
        scores = nn.bmm(q * (d**-0.5), k.permute(0, 2, 1))
        if mask is not None:
            if batch > 1 and mask.ndim == 4:
                scores = (scores.reshape(batch, heads, q.shape[1], k.shape[1]) + mask).reshape(
                    batch * heads, q.shape[1], k.shape[1]
                )
            else:
                scores = scores + mask
        out = nn.bmm(nn.softmax(scores, dim=-1), v)
        if batch == 1:
            return out.permute(1, 0, 2).reshape(1, -1, heads * d)
        return out.reshape(batch, heads, -1, d).permute(0, 2, 1, 3).reshape(batch, -1, heads * d)

    def mha(self, q, k, v, p, mask=None):
        w, b = self.w[p + ".in_proj_weight"], self.w[p + ".in_proj_bias"]
        if q is k and q is v:
            parts = jt.chunk(nn.linear(q, w, b), 3, dim=-1)
        else:
            parts = [
                nn.linear(x, wi, bi)
                for x, wi, bi in zip((q, k, v), jt.chunk(w, 3, 0), jt.chunk(b, 3, 0))
            ]
        return self.linear(self.attention(*parts, 8, mask), p + ".out_proj")

    def dense(self, xs, p):
        # Dense links connect the 1, 3 and 5-wide branches, not just their outputs.
        a = self.cbr(xs, p + ".dense_branch1", True)

        def branch(x, number):
            key = p + ".dense_branch" + number
            return self.cbr(self.cbr(x, key + ".0", True), key + ".1", True)

        b = branch(jt.concat([xs, a], 1), "2")
        c = branch(jt.concat([xs, a, b], 1), "3")
        return jt.concat([a, b, c], 1)

    def adapter(self, x, p, words=None):
        reduced = nn.relu(self.linear(x, p + ".D_fc1"))
        if words is None:
            # Preserve the first token. The text branch sees the remaining 16 tokens.
            xs = reduced[:, 1:].permute(0, 2, 1).unsqueeze(2)
            body = self.dense(xs, p).squeeze(2).permute(0, 2, 1)
            prefix = reduced[:, :1]
        else:
            # DINOv2 has one CLS token and four registers ahead of the patch grid.
            prefix = reduced[:, :5]
            xs = reduced[:, 5:].permute(0, 2, 1).reshape(x.shape[0], 128, self.side, self.side)
            dense = (xs + self.dense(xs, p)).reshape(x.shape[0], 128, -1).permute(0, 2, 1)
            cross = p + ".cross."
            q = self.linear(dense, cross + "image_proj")
            kv = self.linear(words, cross + "text_proj")
            body = self.linear(self.mha(q, kv, kv, cross + "multihead_attn"), cross + "back_proj")
        return self.linear(jt.concat([prefix, body], 1) + reduced, p + ".D_fc2")

    def text(self, ids):
        x = self.w["txt_backbone.token_embedding.weight"][ids]
        x = x + self.w["txt_backbone.positional_embedding"][:17]
        for i in range(12):
            p = f"txt_backbone.transformer.resblocks.{i}."
            z = self.norm(x, p + "ln_1")
            x = x + self.mha(z, z, z, p + "attn", self.causal)
            z = self.linear(self.norm(x, p + "ln_2"), p + "mlp.c_fc")
            y = x + self.linear(z * jt.sigmoid(1.702 * z), p + "mlp.c_proj")
            if i in ADAPTERS:
                a = self.adapter(x, p + "adapter")
                if i == 1:
                    self.record("text_adapter", a)
                y = y + 0.2 * a
            x = y
        words = self.norm(x, "txt_backbone.ln_final")
        self.record("words", words)
        eot = (ids == 49407).float32().unsqueeze(-1)
        sentence = jt.matmul((words * eot).sum(1), self.w["txt_backbone.text_projection"])
        return words, sentence

    def image(self, img, words):
        batch = img.shape[0]
        x = self.conv(img, "dinov2.patch_embed.proj", stride=14)
        x = x.reshape(batch, 768, -1).permute(0, 2, 1)
        cls, regs = self.w["dinov2.cls_token"], self.w["dinov2.register_tokens"]
        if batch > 1:
            cls = cls.broadcast((batch, 1, 768))
            regs = regs.broadcast((batch, 4, 768))
        x = jt.concat([cls, x], 1) + self.pos["dino"]
        x = jt.concat([x[:, :1], regs, x[:, 1:]], 1)
        features = []
        for i in range(12):
            p = f"dinov2.blocks.{i}."
            z = self.norm(x, p + "norm1", 1e-6)
            qkv = jt.chunk(self.linear(z, p + "attn.qkv"), 3, dim=-1)
            x = x + self.w[p + "ls1.gamma"] * self.linear(
                self.attention(*qkv, 12), p + "attn.proj"
            )
            z = self.norm(x, p + "norm2", 1e-6)
            y = self.linear(nn.gelu(self.linear(z, p + "mlp.fc1")), p + "mlp.fc2")
            if i in ADAPTERS:
                a = self.adapter(z, p + "adapter", words)
                if i in (1, 11):
                    self.record("aligner" if i == 1 else "last", a)
                y = y + 0.2 * a
            x = x + self.w[p + "ls2.gamma"] * y
            if i in (4, 8, 11):
                z = self.norm(x, "dinov2.norm", 1e-6) if i == 11 else x
                self.record("final" if i == 11 else f"block{i}", z)
                features.append(
                    z[:, 5:].permute(0, 2, 1).reshape(batch, 768, self.side, self.side)
                )
        return features

    def neck(self, feats, sentence):
        x_batch = sentence.shape[0]
        kv = self.linear(sentence.unsqueeze(1), "neck.txt_proj")
        levels = []
        for i, v in enumerate(feats, 3):
            y = self.cbr(v, f"neck.f{i}_proj", transposed=(i == 5))
            q = y.reshape(x_batch, 512, -1).permute(0, 2, 1)
            fused = q * self.mha(q, kv, kv, f"neck.fusion{i}.multihead_attn")
            levels.append(fused.permute(0, 2, 1).reshape(y.shape))
        y = self.cbr(jt.concat(levels, dim=1), "neck.aggr")
        xy = self.xy if x_batch == 1 else self.xy.broadcast((x_batch, 2, self.side, self.side))
        z = self.cbr(jt.concat([y, xy], dim=1), "neck.coordconv.0.conv1")
        return y + self.cbr(z, "neck.coordconv.1")

    def decoder(self, x, words, pad):
        pos = self.pos["image"]
        keys = words + self.pos["text"]
        batch = x.shape[0]
        x = x.reshape(batch, 512, -1).permute(0, 2, 1)
        if batch > 1:
            pad = pad.reshape(batch, 1, 1, -1)
        for i in range(3):
            p = f"decoder.layers.{i}."
            value = self.norm(x, p + "norm1")
            q = value + pos
            x = x + self.norm(self.mha(q, q, value, p + "self_attn"), p + "self_attn_norm")
            q = self.norm(x, p + "norm2") + pos
            z = self.mha(q, keys, words, p + "multihead_attn", pad)
            x = x + self.norm(z, p + "cross_attn_norm")
            z = nn.relu(self.linear(self.norm(x, p + "norm3"), p + "ffn.0"))
            x = x + self.linear(self.norm(z, p + "ffn.3"), p + "ffn.4")
        return self.norm(x, "decoder.norm").permute(0, 2, 1)

    def projector(self, x, sentence):
        batch = x.shape[0]
        y = x.reshape(batch, 512, self.side, self.side)
        for block in ("1", "3"):
            y = nn.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
            y = self.cbr(y, "proj.vis." + block)
        y = self.conv(y, "proj.vis.4")
        params = self.linear(sentence, "proj.txt")
        kernel = params[:, :-1].reshape(batch, 256, 3, 3)
        if batch > 1:
            y = y.reshape(1, batch * 256, y.shape[2], y.shape[3])
        result = nn.conv2d(y, kernel, padding=1, groups=batch)
        if batch > 1:
            result = result.transpose(0, 1)
        return result + params[:, -1:].reshape(batch, 1, 1, 1)

    def execute(self, img, ids):
        assert tuple(img.shape) == (img.shape[0], 3, self.side * 14, self.side * 14)
        assert tuple(ids.shape) == (img.shape[0], 17)
        words, sentence = self.text(ids)
        x = self.neck(self.image(img, words), sentence)
        self.record("neck", x)
        x = self.decoder(x, words, (ids == 0).float32() * -1e9)
        self.record("decoder", x)
        logits = self.projector(x, sentence)
        self.record("logits", logits)
        return logits
