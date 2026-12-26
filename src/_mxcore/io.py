"""Local BF16 model loading, input handling and standard packed E2M1 storage."""

import hashlib

import torch

from .layers import mods


def model_load(name):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    for layer in model.model.layers:
        projections = mods(layer)
        if any(p.in_features % 32 for p in projections.values()):
            raise ValueError("All seven projection inputs must be Block-32 aligned")
    return model


def tokens(path):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    ids = obj if isinstance(obj, torch.Tensor) else torch.cat([v.reshape(1, -1) for v in obj])
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected an integer token matrix")
    return ids.long()


def pack(q, c, e):
    if (
        c.dtype != torch.uint8
        or c.max() > 15
        or e.min() < -127
        or e.max() > 127
        or not torch.isfinite(q).all()
    ):
        raise ValueError("Invalid quantized matrix")
    packed = c[:, ::2] | (c[:, 1::2] << 4)
    return {"packed": packed, "e8m0": (e + 127).byte()}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
