"""Convert the pinned Auto-AVSR weights into tensors for native Apple Silicon inference."""

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "auto-full.pth"
SHA = "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3"
D, H, LAYERS, V = 768, 12, 6, 5049


def prepare(dest, checkpoint=CHECKPOINT, digest=SHA):
    width, heads, classes, blocks, layers = (D, H, V, 12, LAYERS)
    with checkpoint.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected AVSR checkpoint")
    base = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    out = {}

    def add(key, tensor):
        # Feature channels move to the last axis for Metal. Materialize the
        # new memory order before serializing views with nonstandard strides.
        out[key] = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f2")

    def standard(save, name, flat=False):
        weight = base[name + ".weight"]
        add(save + ".w", weight.squeeze(-1) if flat else weight)
        add(save + ".b", base[name + ".bias"])

    def fused(key, names):
        for part, suffix in [("weight", "w"), ("bias", "b")]:
            add(key + "." + suffix, torch.cat([base[n + "." + part] for n in names]))

    def conv(save, convname, bnname):
        w = base[convname + ".weight"]
        bias = base.get(convname + ".bias", 0)
        scale = base[bnname + ".weight"] / torch.sqrt(base[bnname + ".running_var"] + 1e-5)
        b = base[bnname + ".bias"] + (bias - base[bnname + ".running_mean"]) * scale
        w = w * scale.reshape(-1, *([1] * (w.ndim - 1)))
        add(save + ".w", w.movedim(1, -1))
        add(save + ".b", b)

    root = "encoder.frontend."
    conv("stem", root + "frontend3D.0", root + "frontend3D.1")
    for level in range(1, 5):
        for position in range(2):
            name = f"{root}trunk.layer{level}.{position}."
            key = f"block{level}.{position}."
            for c in ["1", "2"]:
                conv(key + c, name + "conv" + c, name + "bn" + c)
            if level > 1 and not position:
                conv(key + "skip", name + "downsample.0", name + "downsample.1")
    standard("stem_proj", "encoder.embed.0")
    angle = torch.arange(255, -256, -1)[:, None] * torch.exp(
        torch.arange(0, width, 2) * (-math.log(10000) / width)
    )
    pe = torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(-2)
    for i in range(blocks):
        e = f"encoder.encoders.{i}."
        key = f"e{i}."
        for part in ["norm_mha", "self_attn.linear_out"]:
            standard(key + part, e + part)
        for s in ["w_1", "w_2"]:
            standard(key + "feed_forward." + s, e + "feed_forward." + s)
        for part in ["norm_ff", "norm_ff_macaron", "norm_conv", "norm_final"]:
            standard(key + part, e + part)
        for s in ["w_1", "w_2"]:
            standard(key + "feed_forward_macaron." + s, e + "feed_forward_macaron." + s)
        for s in ["pointwise_cov1", "pointwise_cov2"]:
            standard(key + s, e + "conv_module." + s, True)
        conv(key + "dw", e + "conv_module.depthwise_conv", e + "conv_module.norm")
        fused(key + "qkv", [e + "self_attn.linear_" + s for s in "qkv"])
        for c in ["u", "v"]:
            add(key + c, base[e + "self_attn.pos_bias_" + c][None, :, None])
        p = pe @ base[e + "self_attn.linear_pos.weight"].T
        add(key + "pos", p.reshape(511, heads, -1).permute(1, 2, 0)[None])
    standard("last", "encoder.after_norm")
    standard("ctc", "ctc.ctc_lo")
    add("tokens", base["decoder.embed.0.weight"] * math.sqrt(width))
    add("positions", pe[:256].flip(0))
    standard("normalize", "decoder.after_norm")
    standard("output", "decoder.output_layer")
    for i in range(layers):
        key = f"d{i}."
        prefix = f"decoder.decoders.{i}."
        for name in [
            "norm1",
            "norm2",
            "norm3",
            "self_attn.linear_out",
            "src_attn.linear_out",
            "src_attn.linear_q",
            "feed_forward.w_1",
            "feed_forward.w_2",
        ]:
            standard(key + name, prefix + name)
        fused(key + "qkv", [prefix + "self_attn.linear_" + s for s in "qkv"])
        fused(key + "kv", [prefix + "src_attn.linear_" + s for s in "kv"])
    assert out["tokens"].shape == (classes, width)
    assert all(np.isfinite(w).all() for w in out.values())
    tmp = dest.with_name(dest.name + "." + str(os.getpid()) + ".part")
    try:
        save_file(out, str(tmp), metadata={"source": digest})
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    import sys

    prepare(Path(sys.argv[2]), Path(sys.argv[1]))
