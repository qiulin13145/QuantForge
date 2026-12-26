"""Layer-sequential post-training quantization. No task examples enter calibration."""

import tempfile
from pathlib import Path

import torch

from . import checkpoint, feedback, geometry, mx, one_code, recovery, runtime
from .layers import first_calls, forward, mods


def model_load(name):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="sdpa"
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


ABLATIONS = (
    "no-interleave",
    "no-shear",
    "no-diagonal",
    "gptq",
    "nearest",
    "sensitivity",
    "attention-only",
    "mlp-only",
)


def projection(w, x, width, ablation=None):
    if ablation != "no-interleave":
        w = geometry.reorder(w)
        x = geometry.reorder(x)
    chart = geometry.balanced(w, x, width, with_shear=ablation != "no-shear")
    if ablation == "no-diagonal":
        chart["serb_log2"].zero_()
    z, v = geometry.view(x, w, chart)
    if ablation == "gptq":
        q, c, e = feedback.causal(v, feedback.metric(feedback.gram(z), 0.01))
    else:
        q, c, e = feedback.reconstruct(v, z)
    state = dict(**pack(q, c, e), transform=chart["transform"], serb_log2=chart["serb_log2"])
    if ablation != "nearest":
        meta = one_code.build_metadata(v.bfloat16(), q)
        if ablation == "sensitivity":
            meta["K"].zero_()
        state.update(G=meta["G"], K=meta["K"])
    return state


def nearest_state(w, state):
    # Hold the chart fixed for the stage-I ablation.
    inv = torch.linalg.inv(state["transform"].double()).float()
    v = geometry.ms.apply_weight(geometry.reorder(w), inv).float()
    v /= torch.exp2(state["serb_log2"].repeat_interleave(4, 1).reshape(-1))
    return dict(**pack(*mx.encode(v)), transform=state["transform"], serb_log2=state["serb_log2"])


@torch.no_grad()
def quantize(
    model_name, ids, output, *, device="cuda", stage=3, smoke=False, ablation=None, tokenizer=True
):
    """Use the paper split by default. Reduced inputs require explicit smoke mode."""
    if stage not in (1, 2, 3):
        raise ValueError("Unknown stage")
    if not smoke and tuple(ids.shape) != (128, 2048):
        raise ValueError("Expected 128 windows of 2048 tokens")
    if ids.ndim != 2 or len(ids) < 8 or len(ids) % 4 or ids.size(1) < 8:
        raise ValueError(
            "Expected a multiple of four windows, at least eight rows and eight tokens"
        )
    if ablation and (ablation not in ABLATIONS or stage != 3):
        raise ValueError("Use a single within-stage ablation on the full model")
    interleave = ablation != "no-interleave"
    torch.manual_seed(0)
    device = torch.device(device)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    model = model_load(model_name)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        if tokenizer:
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(model_name).save_pretrained(root)
        calls = first_calls(model.to(device), ids, device)
        model.cpu()
        for i, layer in enumerate(model.model.layers):
            layer.to(device)
            _, raw = forward(layer, calls, True)
            states = {}
            export = {}
            for name, p in mods(layer).items():
                x = raw.pop(name).to(device)
                state = projection(p.weight, x, ids.shape[1], ablation)
                states[name] = state
                export[name] = nearest_state(p.weight, state) if stage == 1 else state
                del x, state
            checkpoint.encode_layer(export, root / checkpoint.layer_name(i))
            handles = runtime.mount(layer, states, interleave=interleave)
            calls, _ = forward(layer, calls)
            for h in handles:
                h.remove()
            layer.cpu()
            del raw, states, export, handles
            print(f"Quantized layer {i + 1}/{len(model.model.layers)}", flush=True)
        del calls
        rank = None
        if stage == 3:
            model.to(device)
            for i, layer in enumerate(model.model.layers):
                runtime.mount(
                    layer,
                    checkpoint.read_layer(layer, root / checkpoint.layer_name(i), device),
                    interleave=interleave,
                )
            teacher = model_load(model_name)
            n = len(ids) // 4
            beta, _ = recovery.local(model, teacher, ids[: 2 * n])
            model.cpu()
            teacher.to(device)
            targets = [recovery.representation(teacher, row).cpu() for row in ids[2 * n :]]
            del teacher
            model.to(device)
            step, risks = recovery.fit(model, targets[:n], ids[2 * n : 3 * n], beta)
            if ablation in ("attention-only", "mlp-only"):
                step = recovery.single_direction(risks, int(ablation == "mlp-only"))
            recovery.examine(model, targets[n:], ids[3 * n :], beta, step)
            rank = (beta, step)
        checkpoint.finish(model, root, stage, rank, "smoke" if smoke else "hires", ablation)
        root.rename(output)
    return output
