"""Visual-only MLX inference for FLARE (research benchmark).

Architecture https://arxiv.org/abs/2610.19559
Weights https://huggingface.co/Anony94/FLARE-checkpoints, CC BY-NC 4.0.
This module has no microphone, network, reference text, or lesson access.
"""

import hashlib
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DICT = "aa0e4c431a21162c1c89f79416209a05219546afb63b6847ea3a26bce155ba4e"
SPM = "2a9036f4b50ae0de2a430fc3e9b1e87891e3ecbf56935496e824d9efe032056a"
EOS = 2
CONVERTED = "c9b9e4ecd937b88485f1665e02030246506017b99524324d369a5d816f3301da"


def installed(folder):
    """Optional local reader. Fail closed on incomplete or unverified resources."""
    try:
        with (Path(folder) / "flare.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CONVERTED:
                return None
        model = Flare(folder)
        model.tokens("test")
        return model
    except (OSError, ImportError, RuntimeError, ValueError, KeyError, IndexError):
        return None


def heads(x, n=4):
    return x.reshape(*x.shape[:2], n, -1).swapaxes(1, 2)


def merge(x):
    return x.swapaxes(1, 2).reshape(x.shape[0], x.shape[2], -1)


def check(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected FLARE tokenizer")
    return data


class Flare:
    depth = 18
    channels = 768

    def __init__(self, folder):
        folder = Path(folder)
        data = check(folder / "dict.wrd.txt", DICT)
        self.vocab = ["<s>", "<pad>", "</s>", "<unk>"] + [
            x.split()[0] for x in data.decode().splitlines()
        ]
        self.inv = {s: i for i, s in enumerate(self.vocab)}
        self.spm = check(folder / "spm_unigram1000.model", SPM)
        self.processor = None
        self.m = mx.load(str(folder / "flare.safetensors"))
        if len(self.vocab) != 1000 or len(self.m) != 563:
            raise ValueError("Incomplete visual model")
        # Fairseq padding ID is 1. The first unpadded position is index 2.
        a = np.arange(2, 132, dtype=np.float32)[:, None]
        ex = np.arange(384, dtype=np.float32)[None, :] * (-math.log(10000) / 383)
        z = a * np.exp(ex)
        self.pos = mx.array(np.concatenate([np.sin(z), np.cos(z)], axis=-1), dtype=mx.float16)
        self.stem = mx.contiguous(self.m["cv.frontend3D.0.weight"][..., 0].transpose(0, 2, 3, 1))
        mx.eval(self.m, self.pos, self.stem)

    def text(self, ids):
        return "".join(self.vocab[t] for t in ids if t > 3).replace("▁", " ").strip().lower()

    def tokens(self, phrase):
        if self.processor is None:
            import sentencepiece as sp

            self.processor = sp.SentencePieceProcessor(model_proto=self.spm)
        bits = self.processor.encode(phrase.lower(), out_type=str)
        ids = tuple(self.inv.get(x, 3) for x in bits)
        if not ids or min(ids) < 4 or self.text(ids) != phrase.lower():
            raise ValueError("Caption cannot be encoded")
        return ids

    def linear(self, x, k):
        w = self.m[k + ".weight"]
        b = self.m.get(k + ".bias")
        return x @ w.T if b is None else mx.addmm(b, x, w.T)

    def norm(self, x, k, eps=1e-5):
        return mx.fast.layer_norm(x, self.m[k + ".weight"], self.m[k + ".bias"], eps)

    def rms(self, x, k):
        return mx.fast.rms_norm(x, self.m[k + ".weight"], 1.0e-6)

    def front(self, gray):
        if (
            gray.ndim != 4
            or gray.shape[-2:] != (88, 88)
            or gray.dtype != np.uint8
            or not 8 <= gray.shape[1] <= 206
        ):
            raise ValueError("Invalid video")
        b, t = gray.shape[:2]
        planes = ((mx.array(gray).astype(mx.float32) / 255 - 0.421) / 0.165).astype(mx.float16)
        padded = mx.pad(planes, [(0, 0), (2, 2), (0, 0), (0, 0)])
        n = 88 * 88
        flat = mx.as_strided(padded, (b, t, 88, 88, 5), ((t + 4) * n, n, 88, 1, n)).reshape(
            b * t, 88, 88, 5
        )
        x = self.norm(mx.conv2d(flat, self.stem, stride=4), "cv.frontend3D.1", 1.0e-6)
        for j in range(4):
            if j:
                base = f"cv.trunk.downsample_layers.{j}."
                x = self.norm(x, base + "0", 1.0e-6)
                x = (
                    mx.conv2d(x, self.m[base + "1.weight"], stride=2, padding=int(j == 2))
                    + self.m[base + "1.bias"]
                )
            for i in range(2):
                prefix = f"cv.trunk.stages.{j}.{i}."
                w = self.m[prefix + "dwconv.weight"]
                y = (
                    mx.conv2d(x, w, padding=w.shape[1] // 2, groups=x.shape[-1])
                    + self.m[prefix + "dwconv.bias"]
                )
                z = self.linear(self.norm(y, prefix + "norm", 1.0e-6), prefix + "pwconv1")
                x = x + self.m[prefix + "gamma"] * self.linear(nn.gelu(z), prefix + "pwconv2")
        return self.norm(x.mean(axis=(1, 2)), "cv.trunk.norm", 1.0e-6).reshape(b, t, 768)

    def fuse(self, lips, faces=None):
        lip = self.linear(lips, "lip.proj")
        face = self.linear(faces, "face.proj") if faces is not None else mx.zeros_like(lip)
        # The audio input is always a zero vector at this interface.
        x = mx.concatenate([mx.zeros_like(lip), face, lip], axis=-1)
        return self.linear(self.norm(x, "layer_norm"), "post_extract_proj")

    def blocks(self, x, begin=0, end=18, *, training=False):
        def ffn(y, k):
            a, b = mx.split(self.linear(y, k + "both"), 2, -1)
            return self.linear(nn.silu(a) * b, k + "down_proj")

        def rope(x):
            return mx.fast.rope(x, 64, traditional=False, base=1e6, scale=1.0, offset=0)

        for layer in range(begin, end):
            p = f"encoder.layers.{layer}."
            x = x + 0.5 * ffn(self.rms(x, p + "input_layernorm1"), p + "mlp1.")
            q, k, v = mx.split(
                self.linear(self.rms(x, p + "input_layernorm2"), p + "self_attn.qkv"),
                [768, 896],
                axis=-1,
            )
            q, k, v = rope(heads(q, 12)), rope(heads(k, 2)), heads(v, 2)
            if training:
                # MLX's short-sequence attention kernel does not expose gradients.
                k, v = mx.repeat(k, 6, axis=1), mx.repeat(v, 6, axis=1)
                a = mx.softmax((q * 0.125) @ k.swapaxes(-1, -2), axis=-1, precise=True) @ v
            else:
                a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            x = x + self.linear(merge(a), p + "self_attn.o_proj")
            c = p + "conv.net."
            a, b = mx.split(self.linear(self.rms(x, c + "0"), c + "1"), 2, axis=-1)
            z = (
                mx.conv1d(a * mx.sigmoid(b), self.m[c + "4.conv.weight"], padding=7, groups=768)
                + self.m[c + "4.conv.bias"]
            )
            x = x + self.linear(nn.silu(self.rms(z, c + "6")), c + "8")
            x = x + 0.5 * ffn(self.rms(x, p + "input_layernorm3"), p + "mlp2.")
            x = self.rms(x, p + "post_layernorm")
        return x

    def encode(self, gray, faces=None, update=None):
        if faces is None:
            x = self.fuse(self.front(gray))
        else:
            if faces.shape != gray.shape or faces.dtype != np.uint8:
                raise ValueError("Face stream must match the lip stream")
            together = self.front(np.concatenate([gray, faces], axis=0))
            x = self.fuse(*mx.split(together, 2, axis=0))
        if update:
            layer, fn = update
            return self.blocks(fn(self.blocks(x, end=layer)), begin=layer)
        return self.blocks(x)

    def project(self, x):
        return [
            tuple(
                heads(v)
                for v in mx.split(self.linear(x, f"decoder.layers.{j}.encoder_attn.kv"), 2, -1)
            )
            for j in range(6)
        ]

    def decoder(self, ids, memory, offset=0, cache=None, parents=None, *, training=False):
        out = []
        emb = self.m["decoder.embed_tokens.weight"]
        x = emb[ids] + self.pos[None, offset : offset + ids.shape[1]]
        scale = 192**-0.5
        for i in range(6):
            prefix = f"decoder.layers.{i}."
            q, k, v = [
                heads(p)
                for p in mx.split(
                    self.linear(
                        self.norm(x, prefix + "self_attn_layer_norm"), prefix + "self_attn.qkv"
                    ),
                    3,
                    -1,
                )
            ]
            if cache:
                k = mx.concatenate([cache[i][0][parents], k], axis=2)
                v = mx.concatenate([cache[i][1][parents], v], axis=2)
            out.append((k, v))
            if training:
                if cache or offset:
                    raise ValueError("Use complete sequences when fitting")
                t = ids.shape[1]
                mask = mx.arange(t)[None, :] <= mx.arange(t)[:, None]
                z = (q * scale) @ k.swapaxes(-2, -1)
                a = mx.softmax(mx.where(mask, z, -float("inf")), axis=-1, precise=True) @ v
            else:
                a = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask="causal" if ids.shape[1] > 1 else None
                )
            x = x + self.linear(merge(a), prefix + "self_attn.out_proj")
            q = heads(
                self.linear(
                    self.norm(x, prefix + "encoder_attn_layer_norm"), prefix + "encoder_attn.q_proj"
                )
            )
            k, v = memory[i]
            # The beam dimension shares the same visual memory.
            a = mx.softmax((q * scale) @ k.swapaxes(-2, -1), axis=-1, precise=True) @ v
            x = x + self.linear(merge(a), prefix + "encoder_attn.out_proj")
            x = x + self.linear(
                nn.relu(self.linear(self.norm(x, prefix + "final_layer_norm"), prefix + "fc1")),
                prefix + "fc2",
            )
        logits = (self.norm(x, "decoder.layer_norm") @ emb.T).astype(mx.float32)
        return nn.log_softmax(logits, axis=-1), out

    def score(self, h, paths):
        if not paths or max(map(len, paths)) >= 128:
            raise ValueError("Invalid sequence lengths")
        b, t, _ = h.shape
        n = len(paths)
        width = max(map(len, paths)) + 1
        items = np.full((n, width), 1, dtype=np.int32)
        for j, seq in enumerate(paths):
            items[j, : len(seq)] = seq
            items[j, len(seq)] = EOS
        prev = np.roll(items, 1, axis=1)
        prev[:, 0] = EOS
        # Evaluate independently across cameras without replicating video projections.
        target = mx.array(items)
        rows = []
        for j in range(b):
            p, _ = self.decoder(mx.array(prev), self.project(h[j : j + 1]))
            token = mx.take_along_axis(p, target[..., None], axis=-1)[..., 0]
            rows.append(mx.where(target == 1, 0.0, token).sum(-1))
        return mx.stack(rows)

    def beam(self, h, width=8, weights=None, alpha=1.0, cap=96):
        """Decode open vocabulary captions. No external prompt or reference list."""
        b, t, _ = h.shape
        if not (1 <= width <= 32 and b in (1, 2) and 1 <= cap <= 124):
            raise ValueError("Invalid decoding options")
        if weights is None:
            weights = [1.0] if b == 1 else [0.65, 0.35]
        if len(weights) != b or abs(sum(weights) - 1) > 0.0001:
            raise ValueError("Invalid view weights")
        memory = [self.project(h[j : j + 1]) for j in range(b)]
        cache = [None] * b
        active = [()]
        parent = None
        scores = np.array([0.0], np.float32)
        complete = []
        for i in range(min(t, cap)):
            inp = mx.array([[s[-1] if s else EOS] for s in active])
            log = 0.0
            for j in range(b):
                y, cache[j] = self.decoder(inp, memory[j], i, cache[j], parent)
                log = log + weights[j] * y[:, 0]
            lp = np.asarray(log) + scores[:, None]
            lp[:, [0, 1, 3]] = -np.inf
            flat = lp.ravel()
            best = np.argpartition(-flat, 2 * width)[: 2 * width]
            ordered = best[np.argsort(-flat[best])]
            pool, parents, next_scores = [], [], []
            for rank, index in enumerate(ordered):
                k, token = divmod(int(index), len(self.vocab))
                if token == EOS:
                    if rank < width and i:
                        complete.append((active[k], float(flat[index])))
                    continue
                if len(pool) < width:
                    pool.append(active[k] + (token,))
                    parents.append(k)
                    next_scores.append(flat[index])
            if len(complete) >= width or not pool:
                break
            active = pool
            parent = mx.array(parents)
            scores = np.asarray(next_scores, np.float32)
        ranked, seen = [], set()
        for ids, logp in sorted(complete, key=lambda p: -p[1] / (len(p[0]) + 1) ** alpha):
            sentence = self.text(ids)
            if not sentence or sentence in seen or "{" in sentence:
                continue
            seen.add(sentence)
            ranked.append(dict(line=sentence, ids=ids, score=logp))
        return ranked[:width]

    def choices(self, gray, faces=None, **options):
        start = perf_counter()
        h = self.encode(gray, faces)
        mx.eval(h)
        middle = perf_counter()
        choices = self.beam(h, **options)
        return choices, [(middle - start) * 1000, (perf_counter() - middle) * 1000]
