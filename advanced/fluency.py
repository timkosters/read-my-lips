"""Text-only local language scores for existing visual hypotheses. No generation."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

MODELS = Path(__file__).resolve().parents[1] / "models"


class Fluency:
    def __init__(self, version="0.5", models=MODELS):
        if version not in ("0.5", "1.5", "7"):
            raise ValueError("Unrecognized language model")
        root = models / ("Qwen2.5-" + version + "B-4bit")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        if hasattr(self.tokenizer, "compile"):
            self.tokenizer = self.tokenizer.compile()
        self.cfg = json.loads((root / "config.json").read_text())
        self.m = mx.load(str(root / "model.safetensors"))
        mx.eval(self.m)
        self.q = self.cfg["quantization"]
        if self.q["group_size"] != 64 or self.q["bits"] != 4:
            raise ValueError("Unsupported quantization")
        self.depth = self.cfg["hidden_size"] // self.cfg["num_attention_heads"]
        self.embed = "model.embed_tokens"
        self.output = self.embed if self.cfg["tie_word_embeddings"] else "lm_head"
        self.base = self.cfg["rope_theta"]
        self.eps = self.cfg["rms_norm_eps"]

    def linear(self, x, key):
        y = mx.quantized_matmul(
            x,
            self.m[key + ".weight"],
            self.m[key + ".scales"],
            self.m[key + ".biases"],
            transpose=True,
            group_size=64,
            bits=4,
        )
        if key + ".bias" in self.m:
            y = y + self.m[key + ".bias"]
        return y

    def norm(self, x, key):
        return mx.fast.rms_norm(x, self.m[key + ".weight"], self.eps)

    def features(self, rows):
        b, t = rows.shape
        key = self.embed
        x = mx.dequantize(
            self.m[key + ".weight"][rows],
            self.m[key + ".scales"][rows],
            self.m[key + ".biases"][rows],
            group_size=64,
            bits=4,
        )

        def rotate(x):
            return mx.fast.rope(
                x, self.depth, traditional=False, base=self.base, scale=1.0, offset=0
            )

        for i in range(self.cfg["num_hidden_layers"]):
            prefix = f"model.layers.{i}."
            a = self.norm(x, prefix + "input_layernorm")
            q, k, v = [
                self.linear(a, prefix + "self_attn." + proj + "_proj")
                .reshape(b, t, -1, self.depth)
                .transpose(0, 2, 1, 3)
                for proj in "qkv"
            ]
            z = mx.fast.scaled_dot_product_attention(
                rotate(q), rotate(k), v, scale=self.depth**-0.5, mask="causal"
            )
            x = x + self.linear(
                z.transpose(0, 2, 1, 3).reshape(b, t, -1), prefix + "self_attn.o_proj"
            )
            a = self.norm(x, prefix + "post_attention_layernorm")
            y = nn.silu(self.linear(a, prefix + "mlp.gate_proj")) * self.linear(
                a, prefix + "mlp.up_proj"
            )
            x = x + self.linear(y, prefix + "mlp.down_proj")
        return self.norm(x, "model.norm")

    def ids(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False).ids

    def measure(self, strings, context="", end=False):
        # Rows are candidate continuations of the same conversation. Score
        # only the differing tokens, counting identical prefixes once.
        if not strings:
            return np.array([]), np.array([])
        prefix = self.ids(context.strip())[-44:] if context.strip() else [self.cfg["bos_token_id"]]
        opts = [
            self.ids(
                (" " if context.strip() else "")
                + (s.strip()[:1].upper() + s.strip()[1:])
                + ("." if end else "")
            )[:72]
            for s in strings
        ]
        width = len(prefix) + max(map(len, opts))
        rows = mx.array([prefix + x + [0] * (width - len(prefix) - len(x)) for x in opts])
        feat = self.features(rows[:, :-1])
        pairs = {}
        indices = []
        for i, row in enumerate(opts):
            for j in range(len(row)):
                key = tuple(row[:j])
                if key not in pairs:
                    pairs[key] = (len(pairs), i, len(prefix) + j - 1)
                indices.append((i, pairs[key][0], row[j]))
        if not pairs:
            return np.zeros(len(opts)), np.zeros(len(opts))
        _, a, b = zip(*pairs.values())
        # Avoid retaining a giant [candidates, length, vocab] allocation.
        results = np.zeros(len(opts))
        dst, src, token = map(np.array, zip(*indices))
        for lo in range(0, len(a), 96):
            feat_ix = feat[mx.array(a[lo : lo + 96]), mx.array(b[lo : lo + 96])]
            logits = self.linear(feat_ix, self.output).astype(mx.float32)
            lp = nn.log_softmax(logits, axis=-1)
            keep = (src >= lo) & (src < lo + 96)
            selected = lp[mx.array(src[keep] - lo), mx.array(token[keep])]
            np.add.at(results, dst[keep], np.asarray(selected))
        return results, np.array(list(map(len, opts)))
