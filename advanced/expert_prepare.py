"""Convert the published FLARE-LLM video projector and rank-16 language updates.
Source: https://huggingface.co/Anony94/FLARE-checkpoints (CC BY-NC 4.0).
Modification: tensor names simplified and tensor data converted to half precision.
"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from flare_prepare import original
from safetensors.numpy import save_file

CHECKPOINT = "412a92e1591a5365f53f3e968c83925b4a97b0cc9c8846690736b58dffe0c4c4"


def convert(src, dest):
    if dest.exists():
        raise FileExistsError(dest)
    weights = original(src, CHECKPOINT)
    state = {}
    for name, tensor in weights.items():
        if name.startswith("llm.base_model.model."):
            name = (
                name.removeprefix("llm.base_model.model.")
                .replace(".lora_A.default.weight", ".A")
                .replace(".lora_B.default.weight", ".B")
            )
            if not name.endswith((".A", ".B")):
                raise ValueError("Unknown adapter")
        elif not name.startswith("modality_projection."):
            raise ValueError("Unknown tensor")
        arr = tensor.detach().to(torch.float16).contiguous().numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Invalid tensor")
        state[name] = arr
    if len(state) != 400:
        raise ValueError("Unexpected architecture")
    save_file(state, str(dest))
    dest.chmod(0o600)
    with dest.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    convert(a.src, a.dest)
