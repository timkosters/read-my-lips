"""One-time conversion of the research-only FLARE visual reader to MLX.

Model source: https://huggingface.co/Anony94/FLARE-checkpoints
FLARE, CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
Changes: retain visual inference weights, combine projections, convert to half precision.
No weights or recordings are distributed here.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

REVISION = "6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e"
LARGE = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"


class Ignored:
    """Keep legacy Fairseq dictionary and tokenizer objects inert."""

    def __init__(self, *args, **kw):
        pass

    def __setstate__(self, state):
        pass


def latin1(s, encoding="latin1"):
    if not isinstance(s, str) or encoding != "latin1":
        raise ValueError("Unexpected legacy string")
    return s.encode("latin1")


def original(path, expected=LARGE):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected checkpoint")
    names = [
        "fairseq.data.dictionary.Dictionary",
        "fairseq.data.encoders.sentencepiece_bpe.SentencepieceBPE",
        "sentencepiece.SentencePieceProcessor",
    ]
    with torch.serialization.safe_globals(
        [(Ignored, k) for k in names] + [(latin1, "_codecs.encode")]
    ):
        pkg = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return pkg["model"]


def convert(path, out):
    if out.exists():
        raise FileExistsError(out)
    data = original(path)
    state = {}
    for k, x in data.items():
        k = k.removeprefix("encoder.w2v_model.")
        if k.startswith("feature_extractor_video_lip.resnet."):
            if not torch.equal(x, data["encoder.w2v_model." + k.replace("_lip.", "_face.")]):
                raise ValueError("Unshared visual backbones")
            continue
        if not k.startswith(
            (
                "decoder.",
                "encoder.layers.",
                "feature_extractor_video_",
                "layer_norm.",
                "post_extract_proj.",
            )
        ):
            continue
        k = k.replace("feature_extractor_video_face.resnet.", "cv.")
        k = k.replace("feature_extractor_video_", "")
        if k.startswith("cv.") and x.ndim == 5:
            x = x.permute(0, 2, 3, 4, 1)
        elif k.startswith("cv.") and x.ndim == 4:
            x = x.permute(0, 2, 3, 1)
        elif k.endswith(".conv.net.4.conv.weight"):
            x = x.permute(0, 2, 1)
        state[k] = x

    def join(root, name, keys):
        for attr in ["weight", "bias"]:
            items = [root + k + "." + attr for k in keys]
            if all(k in state for k in items):
                state[root + name + "." + attr] = torch.cat([state.pop(k) for k in items], 0)

    for i in range(18):
        p = f"encoder.layers.{i}."
        join(p + "self_attn.", "qkv", ["q_proj", "k_proj", "v_proj"])
        for sub in ["mlp1.", "mlp2."]:
            join(p + sub, "both", ["gate_proj", "up_proj"])
    for i in range(6):
        p = f"decoder.layers.{i}."
        join(p + "self_attn.", "qkv", ["q_proj", "k_proj", "v_proj"])
        join(p + "encoder_attn.", "kv", ["k_proj", "v_proj"])
    packed = {k: np.ascontiguousarray(v.detach().half().numpy()) for k, v in state.items()}
    if any(not np.isfinite(v).all() for v in packed.values()):
        raise ValueError("Non-finite checkpoint")
    save_file(packed, str(out), metadata={"model": "FLARE cc-by-nc-4.0 " + REVISION})
    print("Converted", len(packed), "tensors", out.stat().st_size, "bytes")


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    convert(args.checkpoint, args.out)
