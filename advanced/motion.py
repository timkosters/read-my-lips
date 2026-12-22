"""Personal visual input for the frozen FLARE-LLM reader.

Only the numerical adapter is needed for prediction. The adapter changes
visual channels according to current and preceding frames. The vocabulary,
prompt and all the original language and vision weights remain frozen.
"""

import hashlib

import mlx.core as mx
import numpy as np
from personal import fit, transform
from speech import resample

MAG = 0.45
RECIPE = {
    "mode": "motion",
    "layer": 0,
    "epochs": 2,
    "batch": 4,
    "seed": 19,
    "lr": 0.002,
    "anchor": 0.5,
    "magnitude": MAG,
}
SHAPES = {"bias": (768,), "gain": (768,), "down": (768, 8), "up": (8, 768), "velocity": (768, 8)}


class MotionReview:
    def __init__(self, reader, params):
        self.reader = reader
        self.params = params
        self.score = reader.score
        self.beam = reader.beam

    def prepare(self, h):
        return self.reader.prepare(transform(h, self.params, 0, magnitude=MAG))


def from_bytes(reader, data, expected):
    if not 79000 < len(data) < 83000:
        raise ValueError("Invalid motion file size")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Changed visual adapter")
    # Validate the same bytes that will be used by the reader.
    import io

    params, meta = mx.load(io.BytesIO(data), format="safetensors", return_metadata=True)
    if (
        meta != {"mode": "motion", "layer": "0", "scale": "1.0"}
        or {k: v.shape for k, v in params.items()} != SHAPES
    ):
        raise ValueError("Invalid motion update")
    if any(
        v.dtype != mx.float32 or not bool(mx.all(mx.isfinite(v) & (mx.abs(v) < 5)))
        for v in params.values()
    ):
        raise ValueError("Invalid motion values")
    return MotionReview(reader, params)


def encode(flare, net, row):
    from scoring import words

    if row.get("meta", {}).get("kind") != "learn":
        raise ValueError("Practice inputs required")
    first = row["front"]
    views = [first]
    if len(row["side"]) >= 8:
        views.append(resample(row["side"], len(first)))
    h = flare.encode(np.stack(views))
    seq = net.ids(" ".join(words(row["ref"])))
    if not seq or len(seq) > 64:
        raise ValueError("Unexpected target length")
    y = mx.array([seq + [net.eos]] * len(views))
    x = net.embedding(y[:, :-1])
    mx.eval(h, x, y)
    return h, x, y


def objective(net, p, example, layer, visual, anchor, magnitude):
    h, x, y = example
    v = transform(h, p, layer, magnitude=magnitude)
    first, kv = net.prepare(v)
    # Short queries can select an inference-only MLX attention kernel.
    # Right padding keeps training differentiable. The causal mask excludes
    # that padding from the original tokens, and it contributes no loss.
    n = x.shape[1]
    padded = mx.pad(x, [(0, 0), (0, 8 - n), (0, 0)]) if n < 6 else x
    rest, _ = net.step(padded, kv, full=True)
    rest = rest[:, :n]
    a = mx.take_along_axis(first, y[:, :1], axis=-1)
    b = mx.take_along_axis(rest, y[:, 1:, None], axis=-1)[:, :, 0]
    ce = -(a[:, 0] + b.sum(axis=1)) / y.shape[1]
    # Limit the change in visual activations away from the base encoder.
    reg = mx.mean(mx.square((v.astype(mx.float32) - h.astype(mx.float32)) / magnitude))
    return ce.mean() + anchor * reg


def train(net, samples):
    net.channels = 768
    return fit(net, samples, loss_fn=objective, **RECIPE)
