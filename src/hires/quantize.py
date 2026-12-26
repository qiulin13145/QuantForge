"""Layer-sequential post-training quantization. No task examples enter calibration."""

import tempfile
from pathlib import Path

import torch

from _mxcore.io import model_load, pack

from . import checkpoint, feedback, geometry, one_code, recovery, runtime
from .layers import first_calls, forward, mods


def projection(w, x, width):
    """Fit the geometry, reconstruct W4, then build one-code A4 statistics."""
    w, x = geometry.reorder(w), geometry.reorder(x)
    chart = geometry.balanced(w, x, width)
    z, v = geometry.view(x, w, chart)
    q, c, e = feedback.reconstruct(v, z)
    meta = one_code.build_metadata(v.bfloat16(), q)
    return {
        **pack(q, c, e),
        "transform": chart["transform"],
        "serb_log2": chart["serb_log2"],
        "G": meta["G"],
        "K": meta["K"],
    }


@torch.no_grad()
def quantize(
    model_name,
    ids,
    output,
    *,
    device="cuda",
    smoke=False,
    tokenizer=True,
    report=None,
    teacher_device=None,
):
    """Build the full three-stage HiRes model from BF16 calibration windows."""
    if not smoke and tuple(ids.shape) != (128, 2048):
        raise ValueError("Expected 128 windows of 2048 tokens")
    if ids.ndim != 2 or len(ids) < 8 or len(ids) % 4 or ids.size(1) < 8:
        raise ValueError(
            "Expected a multiple of four windows, at least eight rows and eight tokens"
        )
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
            for name, p in mods(layer).items():
                states[name] = projection(p.weight, raw.pop(name).to(device), ids.shape[1])
            checkpoint.encode_layer(states, root / checkpoint.layer_name(i))
            handles = runtime.mount(layer, states)
            calls, _ = forward(layer, calls)
            for h in handles:
                h.remove()
            layer.cpu()
            del raw, states, handles
            print(f"Quantized layer {i + 1}/{len(model.model.layers)}", flush=True)
        del calls
        model.to(device)
        for i, layer in enumerate(model.model.layers):
            runtime.mount(
                layer,
                checkpoint.read_layer(layer, root / checkpoint.layer_name(i), device),
            )
        teacher = model_load(model_name)
        n = len(ids) // 4
        beta, _ = recovery.local(model, teacher, ids[: 2 * n])
        model.cpu()
        teacher.to(teacher_device or device)
        targets = [recovery.representation(teacher, row).cpu() for row in ids[2 * n :]]
        del teacher
        model.to(device)
        step, risks = recovery.fit(model, targets[:n], ids[2 * n : 3 * n], beta)
        diagnostics = recovery.examine(model, targets[n:], ids[3 * n :], beta, step)
        if report is not None:
            report.update(risks=risks, step=step.tolist(), verification=diagnostics)
        checkpoint.finish(model, root, beta, step, "smoke" if smoke else "hires")
        root.rename(output)
    return output
