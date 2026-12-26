"""Compact portable checkpoints. The strict W4 payload contains two codes per byte.
FP32 auxiliaries are byte-shuffled and losslessly compressed. Rebuild Q^T Q on load.
"""

import json
import zlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from _mxcore.io import digest

from . import mx
from .layers import mods

LEGACY = "hires-e2m1-e8m0-b32-v1"
V2 = "hires-e2m1-e8m0-b32-v2"
FORMAT = "hires-e2m1-e8m0-b32-v3"


def compress(x):
    if x.dtype != torch.float32:
        raise ValueError("Expected FP32 auxiliary")
    raw = x.cpu().contiguous().view(torch.uint8).reshape(-1, 4).T.contiguous().numpy().tobytes()
    return torch.frombuffer(bytearray(zlib.compress(raw, 1)), dtype=torch.uint8)


def expand(blob, shape):
    import math

    n = 4 * math.prod(shape)
    decoder = zlib.decompressobj()
    data = decoder.decompress(blob.numpy().tobytes(), n + 1)
    if len(data) != n or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid auxiliary payload")
    return (
        torch.frombuffer(bytearray(data), dtype=torch.uint8)
        .reshape(4, -1)
        .T.contiguous()
        .view(torch.float32)
        .reshape(shape)
    )


def encode_layer(states, path):
    data = {}
    for name, st in states.items():
        for key, value in st.items():
            if key == "G":
                continue
            data[name + "." + key] = (
                value.cpu().contiguous() if key in ("packed", "e8m0") else compress(value)
            )
    save_file(data, str(path))


def read_layer(layer, path, device):
    data = load_file(str(path))
    states = {}
    for name, proj in mods(layer).items():
        rows, d = proj.weight.shape
        n = d // 32
        st = {}
        for key, shape in [("packed", (rows, d // 2)), ("e8m0", (rows, n))]:
            v = data.pop(name + "." + key)
            if v.shape != shape or v.dtype != torch.uint8:
                raise ValueError("Invalid MX payload")
            st[key] = v.to(device)
        for key, shape in [("transform", (n, 32, 32)), ("serb_log2", (n, 8)), ("K", (n, 32, 32))]:
            if name + "." + key in data:
                st[key] = expand(data.pop(name + "." + key), shape).to(device)
        states[name] = st
    if data:
        raise ValueError("Unknown checkpoint fields")
    return states


def install_weights(layer, states):
    for name, proj in mods(layer).items():
        s = states[name]
        p = s["packed"]
        e = s["e8m0"].short() - 127
        if (e > 127).any():
            raise ValueError("Reserved E8M0 exponent")
        codes = torch.stack([p & 15, p >> 4], -1).reshape(*e.shape, 32)
        q = mx.decode_codes(codes, e).bfloat16()
        proj.weight.copy_(q.reshape_as(proj.weight))
        if "K" in s and "G" not in s:
            v = q.float().transpose(0, 1)
            s["G"] = torch.bmm(v.mT, v)


def layer_name(i):
    return f"layer-{i:04d}.safetensors"


def diagonal_rule(request, stage, fixed_geometry=False):
    if request == "paper":
        return "nearest" if stage == 1 and not fixed_geometry else "one-code"
    if request == "frozen":
        return "frozen"
    raise ValueError("Choose trial='paper' or trial='frozen' explicitly")


def finish(
    model, root, stage, rank, recipe, ablation, *, trial, trial_request, fixed_geometry=False
):
    if trial != diagonal_rule(trial_request, stage, fixed_geometry):
        raise ValueError("Inconsistent diagonal rule")
    excluded = {id(p.weight) for layer in model.model.layers for p in mods(layer).values()}
    tensors = {
        k: v.detach().cpu().contiguous()
        for k, v in model.named_parameters()
        if id(v) not in excluded
    }
    if rank is not None:
        tensors.update({"hires.beta_z": compress(rank[0]), "hires.step_z": compress(rank[1])})
    model.config.save_pretrained(root)
    save_file(tensors, str(root / "other.safetensors"))
    info = {
        "format": FORMAT,
        "stage": stage,
        "recipe": recipe,
        "ablation": ablation,
        "trial": trial,
        "trial_request": trial_request,
        "fixed_geometry": fixed_geometry,
        "files": {p.name: digest(p) for p in root.iterdir() if p.is_file()},
    }
    (root / "hires.json").write_text(json.dumps(info, indent=2))


@torch.no_grad()
def load_checkpoint(root, device="cuda", optimized=False, stage=None):
    from transformers import AutoConfig, AutoModelForCausalLM

    from .runtime import mount, recover

    root = Path(root)
    info = json.loads((root / "hires.json").read_text())
    if info["format"] not in (FORMAT, V2, LEGACY):
        raise ValueError("Unknown checkpoint format")
    if (
        info["format"] == FORMAT
        and not {"trial_request", "trial", "stage", "fixed_geometry"} <= info.keys()
    ):
        raise ValueError("Missing checkpoint trial provenance")
    if "trial_request" in info and info["trial"] != diagonal_rule(
        info["trial_request"], info["stage"], info["fixed_geometry"]
    ):
        raise ValueError("Inconsistent checkpoint diagonal rule")
    required = {"config.json", "other.safetensors"}
    if not required.issubset(info["files"]):
        raise ValueError("Incomplete manifest")
    for name, h in info["files"].items():
        if Path(name).name != name or digest(root / name) != h:
            raise ValueError(f"Corrupt checkpoint: {name}")
    stage = info["stage"] if stage is None else stage
    if stage != info["stage"] and (info["stage"], stage) != (3, 2):
        raise ValueError("Only a full checkpoint may also be evaluated at stage II")
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    from accelerate import init_empty_weights

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    if any(layer_name(i) not in info["files"] for i in range(len(model.model.layers))):
        raise ValueError("Missing projection file")
    extra = load_file(str(root / "other.safetensors"))
    beta = extra.pop("hires.beta", None)
    step = extra.pop("hires.step", None)
    if "hires.beta_z" in extra or "hires.step_z" in extra:
        if beta is not None or step is not None:
            raise ValueError("Duplicate terminal coefficients")
        beta = expand(extra.pop("hires.beta_z"), (len(model.model.layers), 2))
        step = expand(extra.pop("hires.step_z"), (2,))
    # Replace meta parameters layer by layer. Re-tie embeddings before moving to CUDA.
    _, unexpected = model.load_state_dict(extra, strict=False, assign=True)
    model.tie_weights()
    if unexpected:
        raise ValueError("Unexpected parameters")
    if stage == 3 and (
        beta is None
        or step is None
        or beta.shape != (len(model.model.layers), 2)
        or step.shape != (2,)
    ):
        raise ValueError("Invalid recovery metadata")
    for i, layer in enumerate(model.model.layers):
        for p in mods(layer).values():
            p.weight = torch.nn.Parameter(
                torch.empty_like(p.weight, device=device), requires_grad=False
            )
        layer.to(device)
        states = read_layer(layer, root / layer_name(i), device)
        for state in states.values():
            expected_one = info["stage"] != 1 and info.get("ablation") != "nearest"
            if not {"transform", "serb_log2"} <= state.keys() or ("K" in state) != expected_one:
                raise ValueError("Incomplete operand metadata")
        mount(layer, states, optimized, interleave=info.get("ablation") != "no-interleave")
    model.to(device).eval()
    if stage == 3:
        recover(model, beta, step, optimized)
    return model


def storage(root):
    """Count actual encoded payload bytes, independently of container and tokenizer files."""
    root = Path(root)
    fields = {}
    for path in [*root.glob("layer-*.safetensors"), root / "other.safetensors"]:
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("Malformed SafeTensors header")
            header = json.loads(f.read(size))
        for name, item in header.items():
            if name == "__metadata__":
                continue
            lo, hi = item["data_offsets"]
            label = (
                name.split(".")[-1]
                if path.name != "other.safetensors"
                else ("terminal" if name.startswith("hires.") else "other")
            )
            fields[label] = fields.get(label, 0) + hi - lo
    base = sum(fields.get(k, 0) for k in ("packed", "e8m0", "other"))
    aux = sum(fields.values()) - base
    return {
        "payload_bytes": fields,
        "auxiliary_bytes": aux,
        "base_bytes": base,
        "auxiliary_fraction": aux / base,
        "bundle_bytes": sum(p.stat().st_size for p in root.iterdir() if p.is_file()),
    }


__all__ = ["compress", "digest", "expand", "load_checkpoint", "storage"]
