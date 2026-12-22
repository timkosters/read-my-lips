"""Speaker adaptation upstream of both open-vocabulary visual decoders.

Only the caller allowed to build the training set supplies reference labels.
An inference adapter only sees visual activations and its numerical parameters.
"""

import hashlib
import re

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from metal import EOS, LABELS, MODEL, D
from speech import alignment, resample

CHANNELS = {0: 12.0, 2: 1.6, 4: 1.5, 5: 1.5, 6: 1.5, 7: 1.5, 8: 1.5, 9: 1.2, 12: 0.4}
MODES = ("shift", "film", "linear", "motion")


def initial(mode, width=D):
    if mode not in MODES:
        raise ValueError("Unknown adaptation")
    p = {"bias": mx.zeros(width)}
    if mode != "shift":
        p["gain"] = mx.zeros(width)
    if mode in ["linear", "motion"]:
        p["down"] = mx.random.normal((width, 8)) / width**0.5
        p["up"] = mx.zeros((8, width))
    if mode == "motion":
        p["velocity"] = mx.zeros((width, 8))
    return p


def transform(x, p, layer, scale=1.0, magnitude=None):
    # Cap the change per channel so a short practice set cannot erase
    # the original motion signal. All output symbols share this update.
    mag = CHANNELS[layer] if magnitude is None else magnitude
    z = x.astype(mx.float32) / mag
    change = p["bias"]
    if "gain" in p:
        change = change + p["gain"] * mx.clip(z, -3.0, 3.0)
    if "down" in p:
        feat = z @ p["down"]
        if "velocity" in p:
            prev = mx.concatenate([z[:, :1], z[:, :-1]], axis=1)
            vel = (z - prev) @ p["velocity"]
            feat = feat + vel
        change = change + mx.tanh(feat) @ p["up"]
    return (x + (0.5 * scale * mag) * mx.tanh(2 * change)).astype(x.dtype)


def adapter(p, layer, scale=1.0, magnitude=None):
    return layer, lambda x: transform(x, p, layer, scale, magnitude)


def pack(p, config):
    """Serialize numerical tensors in memory, even if a trial is cancelled."""
    from safetensors.numpy import save

    info = {key: str(value) for key, value in config.items() if key in ("mode", "layer", "scale")}
    data = save({name: np.ascontiguousarray(np.asarray(x)) for name, x in p.items()}, metadata=info)
    return data, hashlib.sha256(data).hexdigest()


def from_bytes(data, expected):
    import io

    if len(data) > 150000 or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unverified personal weights")
    p, info = mx.load(io.BytesIO(data), format="safetensors", return_metadata=True)
    layer = int(info["layer"])
    mode = info["mode"]
    scale = float(info["scale"])
    if mode != "linear" or layer != 6 or scale != 1.0:
        raise ValueError("Invalid weights")
    shapes = {k: x.shape for k, x in initial(mode).items()}
    if {k: x.shape for k, x in p.items()} != shapes:
        raise ValueError("Invalid weight shape")
    if any(
        x.dtype != mx.float32 or not bool(mx.all(mx.isfinite(x) & (mx.abs(x) < 5)))
        for x in p.values()
    ):
        raise ValueError("Bad values")
    return adapter(p, layer, scale)


# Only used by the offline trainer.
def tokens(ref):
    import sentencepiece as sp

    if not hasattr(tokens, "sp"):
        tokens.sp = sp.SentencePieceProcessor(model_file=str(MODEL / "unigram5000.model"))
        tokens.vocab = {w: i for i, w in enumerate(LABELS)}
    parts = tokens.sp.encode(" ".join(re.findall(r"[A-Z0-9']+", ref.upper())), out_type=str)
    seq = [tokens.vocab.get(p, 1) for p in parts]
    if not seq or not all(1 < t < EOS for t in seq):
        raise ValueError("Unsupported training text")
    return seq


def prepare(net, row, layers=(6, 9, 12), flip=False, segment=tokens):
    if row.get("meta", {}).get("kind", "learn") != "learn":
        raise ValueError("Protected test data")
    a = row["front"]
    frames = [a]
    if len(row.get("side", [])):
        frames.append(resample(row["side"], len(a)))
    x = np.stack(frames)
    if flip:
        x = x[:, :, :, ::-1].copy()
    label = " ".join(re.findall("[A-Z0-9']+", row["ref"].upper())).lower()
    ids = list(segment(label))
    if not ids or net.text(ids) != label:
        raise ValueError("Unrepresentable label")
    b, t = x.shape[:2]
    if len(ids) > t:
        raise ValueError("Missing frames")
    hidden = {}
    norm = ((mx.array(x).astype(mx.float32) / 255.0 - 0.421) / 0.165).astype(mx.float16)
    h = net.linear(net.front(norm), "stem_proj") * net.channels**0.5
    for i in range(net.depth + 1):
        if i in layers:
            hidden[i] = h
        if i < net.depth:
            h = net.blocks(h, i, i + 1)
    h = net.norm(h, "last")
    eos = net.classes - 1
    inp = mx.array([[eos] + ids] * b)
    tgt = mx.array([ids + [eos]] * b)
    base = net.probs(h)
    att, _ = net.decoder(inp, net.project(h))
    mx.eval(hidden, base, att)
    target = np.zeros((b, t), np.int32)
    for i, lp in enumerate(np.asarray(base)):
        times = alignment(lp, ids)
        if len(times) != len(ids):
            raise ValueError("Impossible alignment")
        target[i, times] = ids
    # Distill the original next-token distribution on every training prefix.
    teacher = mx.exp(att)
    mx.eval(teacher)
    return dict(
        index=row["index"], x=hidden, inp=inp, tgt=tgt, visual=mx.array(target), teacher=teacher
    )


def objective(net, p, ex, layer, visual, anchor, magnitude=None):
    x = transform(ex["x"][layer], p, layer, magnitude=magnitude)
    h = net.norm(net.blocks(x, layer), "last")
    logits, _ = net.decoder(ex["inp"], net.project(h), training=True)
    truth = mx.take_along_axis(logits, ex["tgt"][..., None], axis=-1)
    ce = -truth.mean()
    if anchor:
        # The teacher is frozen. Its entropy is constant and drops out of the gradient.
        ce = (1 - anchor) * ce - anchor * (ex["teacher"] * logits).sum(-1).mean()
    if visual:
        z = net.probs(h)
        y = ex["visual"]
        weights = mx.where(y == 0, 0.07, 1.0)
        ctc = -mx.take_along_axis(z, y[..., None], axis=-1).squeeze(-1)
        ce = (1 - visual) * ce + visual * (ctc * weights).sum() / weights.sum()
    return ce


def fit(
    net,
    train,
    *,
    layer=6,
    mode="film",
    epochs=3,
    lr=0.006,
    visual=0.35,
    anchor=0.25,
    batch=4,
    seed=19,
    callback=None,
    initial_weights=None,
    magnitude=None,
    loss_fn=objective,
):
    if not train:
        raise ValueError("Training set is empty")
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    p = initial(mode, net.channels) if initial_weights is None else dict(initial_weights)
    step = mx.value_and_grad(lambda w, ex: loss_fn(net, w, ex, layer, visual, anchor, magnitude))
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.08)
    history = []
    for epoch in range(1, epochs + 1):
        ids = rng.permutation(len(train))
        values = []
        for first in range(0, len(ids), batch):
            group = ids[first : first + batch]
            grads = {k: mx.zeros_like(v) for k, v in p.items()}
            for i in group:
                v, g = step(p, train[i])
                grads = {k: a + g[k] / len(group) for k, a in grads.items()}
                mx.eval(v, grads)
                values.append(float(v))
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            p = opt.apply_gradients(grads, p)
            mx.eval(p, opt.state)
        loss = float(np.mean(values))
        if not np.isfinite(loss):
            raise ValueError("Unstable training")
        history.append(loss)
        if callback:
            callback(p, epoch, loss)
    return p, history
