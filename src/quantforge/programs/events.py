"""Optional observation points on the decoder graph. No search policy lives here."""

import torch

from _mxcore.layers import first_calls, out_hidden, replace_hidden, to_dev

from ..protocol import require


def points(layer):
    """Return the residual stream input, submodule and actual addend endpoint."""
    if hasattr(layer, "post_feedforward_layernorm"):
        return (
            (layer, layer.self_attn, layer.post_attention_layernorm),
            (layer.mlp, layer.mlp, layer.post_feedforward_layernorm),
        )
    return (
        (layer.input_layernorm, layer.self_attn, layer.self_attn.o_proj),
        (layer.post_attention_layernorm, layer.mlp, layer.mlp.down_proj),
    )


def source(args, kw):
    return args[0] if args else kw["hidden_states"]


def bounded_sample(value):
    require(
        torch.is_tensor(value) and value.numel() <= 4096 and bool(torch.isfinite(value).all()),
        "Expected up to 4096 finite summary entries",
    )
    return value.contiguous().clone()


def pool(program, values, site, width):
    from .executor import compact

    value = program("pool", torch.stack(values), site)
    return compact(value, {(), (1,), *((k,) for k in range(2, 65)), (width,), (1, width)})


def paired(model, teacher, rows, program):
    """Re-run the BF16 submodule on the exact student input and kwargs."""
    dev = model.device
    calls = first_calls(model, rows, dev)
    states = []
    for i, (block, ref) in enumerate(zip(model.model.layers, teacher.model.layers, strict=True)):
        ref.to(dev)
        data = {}
        hooks = []

        def grab(k, data=data):
            def call(m, args, kw):
                data[k] = (args, kw)

            return call

        def emit(k, data=data):
            def call(m, args, result):
                data[k] = result

            return call

        buf = [[], []]
        try:
            for j, (src, mod, dst) in enumerate(points(block)):
                hooks.append(src.register_forward_pre_hook(grab((j, "stream")), with_kwargs=True))
                hooks.append(mod.register_forward_pre_hook(grab((j, "input")), with_kwargs=True))
                hooks.append(dst.register_forward_hook(emit(j)))
            following = []
            for k, (a, inputs) in enumerate(calls):
                y = out_hidden(block(*to_dev(a, dev), **to_dev(inputs, dev)))
                following.append(replace_hidden(a, inputs, y.cpu()))
                for j, (_, mod, dst) in enumerate(points(ref)):
                    paired_args, kwargs = data[j, "input"]
                    target = out_hidden(mod(*paired_args, **kwargs))
                    if hasattr(ref, "post_feedforward_layernorm"):
                        target = dst(target)
                    r = source(*data[j, "stream"])
                    summary = program(
                        "sample", r[0].float(), data[j][0].float(), target[0].float(), 2 * i + j, k
                    )
                    buf[j].append(bounded_sample(summary))
                data.clear()
            calls = following
            states.extend(pool(program, v, 2 * i + j, y.shape[-1]) for j, v in enumerate(buf))
        finally:
            for h in hooks:
                h.remove()
            ref.cpu()
    return states


def jvp(model, x, v):
    """Directional derivative of the frozen RMS normalization and linear head."""
    require(x.shape == v.shape and x.ndim == 2 and x.size(0) <= 64, "Invalid readout batch")
    norm = model.model.norm
    r = (x.float().square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
    tangent = (v.float() - x * (x * v).mean(-1, keepdim=True) * r.square()) * r
    return torch.nn.functional.linear(
        (tangent * norm.weight.float()).bfloat16(), model.lm_head.weight
    ).float()


def readout(model, rows, targets, program, stream):
    """Let the candidate reduce bounded samples of the output distribution."""
    from .evaluation import hidden

    buf = []

    def save_input(mod, args):
        stream["hidden"] = args[0]

    hook = model.model.norm.register_forward_pre_hook(save_input)
    try:
        for j, (row, target) in enumerate(zip(rows, targets, strict=True)):
            u = hidden(model, row)
            x = stream.pop("hidden")[0, :-1].float()
            mem = stream.pop("memory")[:-1]
            stride = program("stride") if "stride" in program.funcs else 1
            require(type(stride) is int and 1 <= stride <= len(u), "Bad readout stride")
            ix = torch.arange(j % stride, len(u), stride, device=x.device)
            for sel in ix.split(64):
                t = model.lm_head(target[sel.cpu()].to(x.device)).float()
                z = model.lm_head(u[sel]).float()
                features = mem[sel].transpose(0, 1)
                deriv = (
                    torch.stack([jvp(model, x[sel], v) for v in features])
                    if len(features)
                    else z.new_empty(0, *z.shape)
                )
                buf.append(bounded_sample(program("read", z, t, deriv, j)))
    finally:
        hook.remove()
    state = pool(program, buf, -1, x.shape[1])

    def apply(mod, args):
        y = args[0]
        memory = stream.pop("memory")

        def row(a, m):
            value = program("output", a[None], m, state)
            require(value.shape == (1, a.shape[-1]), "Invalid output shape")
            return value[0]

        out = torch.vmap(row, randomness="error", chunk_size=128)(y.flatten(0, -2).float(), memory)
        out = out.reshape_as(y).to(y.dtype)
        require(bool(torch.isfinite(out).all()), "Nonfinite output")
        return (out, *args[1:])

    model.model.norm.register_forward_pre_hook(apply)
