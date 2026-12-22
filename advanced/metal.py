"""Apple Silicon visual encoder. Input contains mouth pixels only, in camera order."""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models"
D, H, V = 768, 12, 5049
LABELS = json.loads((MODEL / "tokens.json").read_text())
EOS = V - 1


def heads(x):
    return x.reshape(x.shape[0], x.shape[1], -1, 64).transpose(0, 2, 1, 3)


def merge(x):
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)


def text(ids):
    return "".join(LABELS[i] for i in ids if 1 < i < EOS).replace("▁", " ").strip().lower()


class Vision:
    # Both visual backbones use 64 channels per attention head.
    layers, classes = 6, V
    channels, depth = D, 12
    text = staticmethod(text)

    def __init__(self, weights=MODEL / "visual-mlx.safetensors"):
        self.m = mx.load(str(weights))
        mx.eval(self.m)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.stem = self.m["stem.w"].squeeze(-1).transpose(0, 2, 3, 1)

    def norm(self, x, name):
        return mx.fast.layer_norm(x, self.m[name + ".w"], self.m[name + ".b"], 1e-12)

    def linear(self, x, name):
        return mx.addmm(self.m[name + ".b"], x, self.m[name + ".w"].T)

    def front(self, pixels):
        # Rewrite the first temporal convolution as one 2D convolution with
        # five neighboring frames as channels. No time padding across streams.
        b, t = pixels.shape[:2]
        k = 88 * 88
        padded = mx.pad(pixels, [(0, 0), (2, 2), (0, 0), (0, 0)])
        x = mx.as_strided(padded, (b, t, 88, 88, 5), ((t + 4) * k, k, 88, 1, k))
        x = mx.conv2d(x.reshape(-1, 88, 88, 5), self.stem, stride=2, padding=3)
        x = self.pool(nn.silu(x + self.m["stem.b"]))
        for i in range(1, 5):
            for j in range(2):
                key = f"block{i}.{j}."

                def conv(x, name, stride=1, pad=1):
                    return (
                        mx.conv2d(x, self.m[key + name + ".w"], stride=stride, padding=pad)
                        + self.m[key + name + ".b"]
                    )

                reduce = i > 1 and j == 0
                shortcut = conv(x, "skip", 2, 0) if reduce else x
                x = nn.silu(conv(nn.silu(conv(x, "1", 2 if reduce else 1)), "2") + shortcut)
        return x.mean(axis=(1, 2)).reshape(b, t, 512)

    def blocks(self, x, begin=0, end=12):
        b, t = x.shape[:2]
        if not (1 <= t <= 256):
            raise ValueError("Invalid input length")
        for layer in range(begin, end):
            k = f"e{layer}."

            def ff(x, s):
                y = self.norm(x, k + "norm_ff" + s)
                return x + 0.5 * self.linear(
                    nn.relu(self.linear(y, k + "feed_forward" + s + ".w_1")),
                    k + "feed_forward" + s + ".w_2",
                )

            x = ff(x, "_macaron")
            q, key, v = [
                heads(y)
                for y in mx.split(self.linear(self.norm(x, k + "norm_mha"), k + "qkv"), 3, axis=-1)
            ]
            content = (q + self.m[k + "u"]) @ key.swapaxes(-2, -1)
            pos = (q + self.m[k + "v"]) @ self.m[k + "pos"][:, :, :, 256 - t : 255 + t]
            pos = (
                mx.pad(pos, [(0, 0), (0, 0), (0, 0), (1, 0)])
                .reshape(b, H, 2 * t, t)[:, :, 1:]
                .reshape(b, H, t, 2 * t - 1)[:, :, :, :t]
            )
            att = mx.softmax((content + pos) * 0.125, axis=-1, precise=True)
            x = x + self.linear(merge(att @ v), k + "self_attn.linear_out")
            z = self.linear(self.norm(x, k + "norm_conv"), k + "pointwise_cov1")
            a, c = mx.split(z, 2, axis=-1)
            z = (
                mx.conv1d(a * mx.sigmoid(c), self.m[k + "dw.w"], padding=15, groups=D)
                + self.m[k + "dw.b"]
            )
            x = x + self.linear(nn.silu(z), k + "pointwise_cov2")
            x = self.norm(ff(x, ""), k + "norm_final")
        return x

    def encode(self, gray, gain=1.0, update=None, *, recent=None):
        x = mx.array(gray).reshape(-1, gray.shape[-3], 88, 88)
        norm = ((x.astype(mx.float32) / 255.0 - 0.421) * (gain / 0.165)).astype(mx.float16)
        pixels = self.front(norm) if recent is None else recent.front(gray, norm)
        h = self.linear(pixels, "stem_proj") * math.sqrt(D)
        if update:
            at, fn = update
            h = fn(self.blocks(h, 0, at))
            h = self.blocks(h, at)
        else:
            h = self.blocks(h)
        return self.norm(h, "last")

    def probs(self, h):
        return nn.log_softmax(self.linear(h, "ctc").astype(mx.float32), axis=-1)

    def project(self, h):
        return [
            tuple(heads(x) for x in mx.split(self.linear(h, f"d{i}.kv"), 2, axis=-1))
            for i in range(self.layers)
        ]

    def decoder(self, ids, memory, offset=0, cache=None, parents=None, training=False):
        def attend(q, k, v, causal=False):
            if not training:
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=0.125, mask="causal" if causal else None
                )
            # Short prefixes hit the inference-only vector kernel in MLX.
            scores = (q @ k.swapaxes(-2, -1)) * 0.125
            if causal:
                indices = mx.arange(q.shape[2])
                scores = mx.where(indices[:, None] >= indices, scores, -float("inf"))
            return mx.softmax(scores, axis=-1, precise=True) @ v

        x = self.m["tokens"][ids] + self.m["positions"][offset : offset + ids.shape[1]]
        saved = []
        for i, (ks, vs) in enumerate(memory):
            k = f"d{i}."
            q, ky, v = [
                heads(y)
                for y in mx.split(self.linear(self.norm(x, k + "norm1"), k + "qkv"), 3, axis=-1)
            ]
            if cache:
                ky = mx.concatenate([cache[i][0][parents], ky], axis=2)
                v = mx.concatenate([cache[i][1][parents], v], axis=2)
            saved.append((ky, v))
            a = attend(q, ky, v, ids.shape[1] > 1)
            x = x + self.linear(merge(a), k + "self_attn.linear_out")
            q = heads(self.linear(self.norm(x, k + "norm2"), k + "src_attn.linear_q"))
            if ks.shape[0] != q.shape[0]:
                ks, vs = (mx.repeat(y, q.shape[0] // ks.shape[0], axis=0) for y in (ks, vs))
            a = attend(q, ks, vs)
            x = x + self.linear(merge(a), k + "src_attn.linear_out")
            z = self.linear(self.norm(x, k + "norm3"), k + "feed_forward.w_1")
            x = x + self.linear(nn.relu(z), k + "feed_forward.w_2")
        logits = self.linear(self.norm(x, "normalize"), "output").astype(mx.float32)
        return nn.log_softmax(logits, axis=-1), saved

    def score(self, h, paths):
        eos = self.classes - 1
        n = len(paths)
        length = max(map(len, paths)) + 1
        rows = mx.array([[eos] + list(p) + [eos] * (length - len(p)) for p in paths])
        count = mx.array([len(p) + 1 for p in paths])
        logits, _ = self.decoder(mx.tile(rows[:, :-1], (len(h), 1)), self.project(h))
        target = mx.tile(rows[:, 1:], (len(h), 1))
        scores = mx.take_along_axis(logits, target[..., None], axis=-1).squeeze(-1)
        scores = scores.reshape(len(h), n, length) * (mx.arange(length) < count[:, None])
        return scores.sum(-1)

    def generate(self, h, width=5, steps=36, weights=None, penalty=0.0, *, pack=False):
        vocab = self.classes
        eos = vocab - 1
        views = h.shape[0]
        if weights is None:
            weights = [1 / views] * views
        weight = mx.array(weights).reshape(views, 1, 1)
        memory = self.project(h)
        cache = parents = None
        current = mx.full((views, 1), eos, dtype=mx.int32)
        prefixes = [()]
        scores = np.zeros(1, dtype=np.float32)
        done = []
        for t in range(steps):
            n = len(prefixes)
            # All beams for this request attend to the same visual memory.
            # Build the expanded keys and values once, after the first token.
            if pack and t == 1 and n == 8 and views <= 2:
                memory = [
                    tuple(mx.contiguous(mx.repeat(y, n, axis=0)) for y in pair) for pair in memory
                ]
            p, cache = self.decoder(current, memory, t, cache, parents)
            p = p.reshape(views, n, vocab)
            total = (p * weight).sum(0) if views > 1 else p[0]
            total = np.asarray(total) + scores[:, None]
            total[:, :2] = -np.inf
            best = total.max()
            for i, s in enumerate(total[:, eos]):
                if s >= best - 10:
                    done.append((prefixes[i], float(s)))
            total[:, eos] = -np.inf
            selected = np.argpartition(-total.ravel(), width)[:width]
            ids = selected[np.argsort(-total.ravel()[selected])]
            scores = total.ravel()[ids]
            if (
                done
                and scores[0] + penalty * (t + 1)
                < max(s + penalty * len(seq) for seq, s in done) - 4
            ):
                break
            source = ids // vocab
            following = ids % vocab
            parents = mx.array(
                (source[None, :] + np.arange(views)[:, None] * n).ravel(), dtype=mx.int32
            )
            current = mx.array(np.tile(following, views).reshape(-1, 1), dtype=mx.int32)
            prefixes = [prefixes[j] + (int(tok),) for j, tok in zip(source, following)]
        return sorted(done, key=lambda r: r[1] + penalty * len(r[0]), reverse=True)
