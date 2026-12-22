"""Visual FLARE-LLM inference on Apple Silicon for noncommercial research.
FLARE weights: https://huggingface.co/Anony94/FLARE-checkpoints, CC BY-NC 4.0.
https://github.com/jxzhanggg/FLARE/tree/main/flare_llm
Math reimplemented in MLX with incremental beam search, batched camera views
and a low-memory Qwen2.5 base. A fixed transcription cue is the only prompt.
"""

import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from fluency import Fluency

ADAPTER = "6ddddb890e99323c303dac3cbc88653a96c696cfb3b6e8209e0fe250b7cfafa5"
BASE = "7a2b362810f9ef98971aff4e2aa2c7bf3f881dec59b299e3909e72e51c5f14a9"
VOCABULARY_SHA256 = "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"
FILES = {
    "config.json": "1a6b1197aa7aa82dba3bb5bcbc181973c14dbe98a4e659977ced12b4d48ae4e7",
    "tokenizer.json": VOCABULARY_SHA256,
    "model.safetensors": BASE,
}
MIX = (0.50, 0.55)
WIDTH = 4
LIMIT = 10
GUARD = "joint-evidence-1"
# Score entire candidate paths, including the end token, in one parallel
# pass. This log likelihood threshold is a search heuristic only.
VERIFY_BATCH = 6
VERIFY_LOGP = -1.50
SCORE_TOKENS = 256
# Kernel rounding varies with batch shape. Use the original batch of
# six whenever a borderline score might skip an independent search.
VERIFY_MARGIN = 0.08


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Unverified visual language model")


def installed(folder):
    path = folder / "flare-llm.safetensors"
    if not path.is_file():
        return None
    try:
        for name, digest in FILES.items():
            verify(folder / "Qwen2.5-7B-4bit" / name, digest)
        return VisualLLM(path, folder)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, ImportError):
        return None


def supported_options(joint, scores):
    """Keep every original visual choice. A new, longer language-model
    completion must win on some evidence besides its length bonuses.
    Do not strip repetitions. Real repeated speech is a valid hypothesis.
    """

    def evidence(r):
        return (*r["a"][:2], r["f"][0], r["lm"], scores[r["line"]][0])

    pool = [r for r in joint if r["line"] in scores]
    old = [r for r in pool if "arank" in r or "frank" in r]
    for r in pool:
        if "arank" not in r and "frank" not in r:
            n = len(r["line"].split())
            if any(
                len(other["line"].split()) < n
                and all(a > b for a, b in zip(evidence(other), evidence(r)))
                for other in old
            ):
                continue
        yield r


class Opinion:
    """One visual window only. Never keep the attention cache between takes."""

    def __init__(self, expert, share=0.35, memo=False):
        self.expert = expert
        self.share = share
        self.memo = memo
        self.confirmed = False

    def propose(self, h, shortlist=()):
        self.context = self.expert.prepare(h)
        self.confirmed = False
        self.prefetched = {}
        if shortlist:
            names = [r["line"] for r in shortlist[:VERIFY_BATCH]]
            try:
                pairs = None
                if self.memo and len(shortlist) > VERIFY_BATCH:
                    # Verify six paths as before. If the next four also fit
                    # a small batch, compute them in the same GPU pass.
                    paths = [r["line"] for r in shortlist[:LIMIT]]
                    model = getattr(self.expert, "reader", self.expert)
                    try:
                        width = max(len(model.ids(s)) for s in paths)
                        if width * len(paths) * h.shape[0] <= SCORE_TOKENS:
                            all_scores = self.expert.score(self.context, paths, weight=self.share)
                            if len(all_scores) == len(paths) and all(
                                2 <= n <= 97 and np.isfinite(p) and p <= 0 for p, n in all_scores
                            ):
                                provisional = all_scores[: len(names)]
                                if (
                                    abs(max(p for p, _ in provisional) - VERIFY_LOGP)
                                    > VERIFY_MARGIN
                                ):
                                    pairs = provisional
                                    self.prefetched = dict(zip(paths, all_scores))
                    except (ValueError, RuntimeError, OverflowError, AttributeError, TypeError):
                        pass
                if pairs is None:
                    pairs = self.expert.score(self.context, names, weight=self.share)
                if (
                    len(names) == len(pairs)
                    and all(2 <= n <= 97 and np.isfinite(p) and p <= 0 for p, n in pairs)
                    and max(p for p, _ in pairs) >= VERIFY_LOGP
                ):
                    self.scores = dict(zip(names, pairs))
                    self.confirmed = True
                    return []
            except (ValueError, RuntimeError, OverflowError):
                pass
        # Free search always starts from the unmodified visual context.
        # Only the same exact paths can reuse scores after the search.
        items = self.expert.beam(h, width=WIDTH, prepared=self.context, weight=self.share)
        self.scores = {r["line"]: (r["p"], r["n"]) for r in items}
        return list(self.scores)

    def choose(self, joint, score):
        limit = LIMIT - len(self.scores) if self.confirmed else LIMIT
        names = [c["line"] for c in joint if c["line"] not in self.scores][:limit]
        if self.prefetched:
            # Decide the eligible set first. In particular, a prefetched
            # caption never gains a slot or overrides a generated score.
            self.scores.update((n, self.prefetched[n]) for n in names if n in self.prefetched)
            names = [n for n in names if n not in self.prefetched]
        for i in range(0, len(names), 6):
            group = names[i : i + 6]
            self.scores.update(
                zip(group, self.expert.score(self.context, group, weight=self.share))
            )
        mix, per = MIX

        def blend(row):
            logp, n = self.scores[row["line"]]
            return (1.0 - mix) * score(row) + mix * (logp + per * n)

        options = [(blend(row), row) for row in supported_options(joint, self.scores)]
        if not options or not all(np.isfinite(v) for v, _ in options):
            raise ValueError("No usable review")
        return sorted(options, key=lambda p: -p[0])


class VisualLLM(Fluency):
    def __init__(self, path, models):
        verify(Path(path), ADAPTER)
        super().__init__("7", models)
        self.v = mx.load(str(path))
        self.eos = self.cfg["eos_token_id"]
        if len(self.v) != 400 or self.eos != 151643 or self.cfg["num_hidden_layers"] != 28:
            raise ValueError("Unexpected FLARE-LLM base model")
        self.dtype = self.m["model.norm.weight"].dtype
        self.v = {k: x.astype(self.dtype) for k, x in self.v.items()}
        self.prefix = self.ids("A")
        self.suffix = self.ids("transcribe the video: ") + [self.eos]
        mx.eval(self.v)

    def projection(self, x):
        state = self.v

        def linear(y, i):
            k = "modality_projection." + str(i) + "."
            return y @ state[k + "weight"].T + state[k + "bias"]

        projected = linear(nn.gelu(linear(x.astype(self.dtype), 0)), 2)
        return mx.fast.layer_norm(
            projected,
            state["modality_projection.3.weight"],
            state["modality_projection.3.bias"],
            1.0e-5,
        )

    def linear(self, x, key):
        return super().linear(x, key) + ((x @ self.v[key + ".A"].T) @ self.v[key + ".B"].T) * 2.0

    def embedding(self, token):
        key = self.embed
        return mx.dequantize(
            self.m[key + ".weight"][token],
            self.m[key + ".scales"][token],
            self.m[key + ".biases"][token],
            group_size=64,
            bits=4,
        )

    def prompt(self, h):
        p = self.embedding(mx.array([self.prefix] * len(h)))
        tail = self.embedding(mx.array([self.suffix] * len(h)))
        return mx.concatenate([p, self.projection(h), tail], axis=1)

    def step(self, x, cache=None, parents=None, full=False):
        b, t = x.shape[:2]
        offset = cache[0][0].shape[2] if cache else 0

        def pos(y):
            return mx.fast.rope(
                y, self.depth, traditional=False, base=self.base, scale=1.0, offset=offset
            )

        kv = []
        for i in range(self.cfg["num_hidden_layers"]):
            key = f"model.layers.{i}."
            z = self.norm(x, key + "input_layernorm")
            q, k, v = [
                self.linear(z, key + "self_attn." + s + "_proj")
                .reshape(b, t, -1, self.depth)
                .transpose(0, 2, 1, 3)
                for s in "qkv"
            ]
            q = pos(q)
            k = pos(k)
            if cache:
                ck, cv = cache[i]
                if parents is not None:
                    ck, cv = ck[parents], cv[parents]
                k = mx.concatenate([ck, k], axis=2)
                v = mx.concatenate([cv, v], axis=2)
            kv.append((k, v))
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.depth**-0.5, mask="causal" if t > 1 else None
            )
            x = x + self.linear(y.transpose(0, 2, 1, 3).reshape(b, t, -1), key + "self_attn.o_proj")
            z = self.norm(x, key + "post_attention_layernorm")
            y = nn.silu(self.linear(z, key + "mlp.gate_proj")) * self.linear(z, key + "mlp.up_proj")
            x = x + self.linear(y, key + "mlp.down_proj")
        if not full:
            x = x[:, -1]
        logits = self.linear(self.norm(x, "model.norm"), self.output)
        return nn.log_softmax(logits.astype(mx.float32), axis=-1), kv

    def prepare(self, h):
        return self.step(self.prompt(h))

    def score(self, prepared, strings, weight=0.35):
        """Reuse visual tokens and teacher-force only the proposed continuations."""
        if not strings:
            return []
        first, kv = prepared
        b = first.shape[0]
        weights = mx.array([1.0] if b == 1 else [1.0 - weight, weight])
        paths = [self.ids(s) for s in strings]
        width = max(map(len, paths))
        if not 1 <= width <= 96 or len(paths) > 24 or not all(paths):
            raise ValueError("Unusable sentence")
        batch = mx.array([s + [self.eos] * (width - len(s)) for s in paths for _ in range(b)])
        parent = mx.tile(mx.arange(b), len(paths))
        rest, _ = self.step(self.embedding(batch), kv, parent, full=True)
        target = mx.concatenate([batch, mx.full((batch.shape[0], 1), self.eos)], axis=1)
        p0 = mx.take_along_axis(first[parent], target[:, :1], axis=1)
        part = mx.take_along_axis(rest, target[:, 1:, None], axis=2)[:, :, 0]
        lengths = mx.array([len(s) for s in paths for _ in range(b)])
        tail = mx.where(mx.arange(width)[None, :] < lengths[:, None], part, 0.0).sum(1)
        score = (((tail + p0[:, 0]).reshape(-1, b)) * weights[None, :]).sum(1)
        return [[float(v), len(s) + 1] for v, s in zip(score.tolist(), paths)]

    def beam(self, h, width=3, cap=64, weight=0.35, prepared=None):
        """Weight the simultaneous camera views at every generated token."""
        b, t = h.shape[:2]
        if b not in (1, 2) or not 1 <= width <= 10 or t > 206 or cap > 96:
            raise ValueError("Invalid visual context")
        weights = mx.array([1.0] if b == 1 else [1.0 - weight, weight])
        if prepared is None:
            prepared = self.prepare(h)
        live = [()]
        scores = mx.zeros((1,))
        parents = None
        cache = None
        x = None
        finished = []
        for _ in range(min(cap, t + 1)):
            logp, cache = prepared if cache is None else self.step(x, cache, parents)
            m = logp.shape[-1]
            prob = (logp.reshape(len(live), b, m) * weights[None, :, None]).sum(1)
            values = (prob + scores[:, None]).reshape(-1)
            best = mx.argpartition(-values, width)[:width]
            top = values[best]
            mx.eval(best, top, cache)
            next_live = []
            next_scores = []
            ix = []
            for index, score in sorted(zip(best.tolist(), top.tolist()), key=lambda a: -a[1]):
                i, token = divmod(index, m)
                if token == self.eos:
                    if live[i]:
                        line = self.tokenizer.decode(
                            list(live[i]), skip_special_tokens=True
                        ).strip()
                        if line:
                            finished.append(dict(line=line, p=score, n=len(live[i]) + 1))
                    width -= 1
                    continue
                next_live.append(live[i] + (token,))
                next_scores.append(score)
                ix.extend(range(i * b, (i + 1) * b))
            if not next_live:
                break
            live = next_live
            x = self.embedding(mx.array([[candidate[-1]] for candidate in live for _ in range(b)]))
            parents = mx.array(ix)
            scores = mx.array(next_scores)
        return sorted(finished, key=lambda y: -y["p"] / y["n"])
