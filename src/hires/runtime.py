"""Reference hooks and optional fused inference hooks."""

from . import geometry, mx, one_code, recovery
from .checkpoint import install_weights
from .layers import mods


def activate(x, chart, meta, interleave=True):
    if chart:
        x = geometry.transformed_input(geometry.reorder(x) if interleave else x, chart)
    if not meta:
        return mx.strict(x)
    if x.is_cuda:
        from .one_code_gpu import fast

        return fast(x, mx, meta)
    return one_code.select(x, mx, meta, "candidate")


def hook(s, interleave=True):
    chart = {k: s[k] for k in ("transform", "serb_log2") if k in s}
    meta = {k: s[k] for k in ("G", "K") if k in s}

    def apply(module, args):
        return (activate(args[0], chart, meta, interleave), *args[1:])

    return apply


def mount(layer, states, optimized=False, interleave=True):
    install_weights(layer, states)
    if optimized and interleave and next(layer.parameters()).is_cuda and "K" in states["q_proj"]:
        from .kernels import grouped_hooks

        return grouped_hooks(mods(layer), states)
    return [
        proj.register_forward_pre_hook(hook(states[name], interleave))
        for name, proj in mods(layer).items()
    ]


def recover(model, beta, step, optimized=False):
    if optimized and model.device.type == "cuda" and model.config.hidden_size in (4096, 5120):
        from .kernels import Terminal

        rt = Terminal(model, beta, step)
        rt.validate = False
        return rt
    return recovery.Accumulate(model, beta, step)
