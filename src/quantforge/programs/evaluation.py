"""Generic decoder hooks and independent teacher diagnostics.

No learned modification is installed unless a program defines it. The evaluator
does not choose a statistic, fit coefficients or prescribe where to intervene.
"""

import torch

from _mxcore.layers import out_hidden

from ..protocol import require
from .events import paired, points, readout, source


def hidden(model, row):
    return model.model(input_ids=row[None].to(model.device), use_cache=False).last_hidden_state[
        0, :-1
    ]


def samples(model, rows, with_inputs):
    # Same deterministic token positions in both networks. Keep only a bounded
    # sample per layer on host, independent of total calibration length.
    values = [[] for _ in model.model.layers]
    hooks = []

    def record(i):
        def sample(mod, args, kw, result):
            y = out_hidden(result)
            x = args[0] if args else kw["hidden_states"]
            step = max(1, y.shape[1] // 8)
            data = [x, y] if with_inputs else [y]
            values[i].append(torch.stack([t[0, ::step][:8].detach().cpu() for t in data]))

        return sample

    try:
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(record(i), with_kwargs=True))
        for row in rows:
            hidden(model, row)
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(v, dim=1) for v in values]


def attach(model, program, states, branches):
    """Program-defined token-local maps. Scratch is reset on every forward."""
    n = len(states)
    stream = {}
    slots = program("slots") if "slots" in program.funcs else 0
    require(type(slots) is int and 0 <= slots <= 8, "Invalid scratch width")
    memory = None

    def stash(mod, args, kw):
        stream["input"] = source(args, kw)

    def register(i):
        def apply(mod, args, kw, result):
            nonlocal memory
            y = out_hidden(result)
            x = stream.pop("input") if branches else source(args, kw)
            d = y.size(-1)
            if i == 0:
                memory = torch.zeros(y.numel() // d, slots, d, device=y.device)

            def row(a, b, m):
                z, r = program("layer", a[None], b[None], m, states[i], i, n)
                require(
                    z.shape == (1, d) and r.shape == (slots, d), "Layer output or scratch shape"
                )
                return z[0], r.float()

            z, memory = torch.vmap(row, randomness="error", chunk_size=128)(
                x.reshape(-1, d).float(), y.reshape(-1, d).float(), memory
            )
            z = z.reshape_as(y).to(y.dtype)
            require(
                bool(torch.isfinite(z).all() & torch.isfinite(memory).all()),
                "Nonfinite layer output",
            )
            if i + 1 == n:
                if "read" in program.funcs:
                    stream["memory"] = memory.contiguous().clone()
                memory = None
            else:
                memory = memory.contiguous().clone()
            return (z, *result[1:]) if isinstance(result, tuple) else z

        return apply

    for i, layer in enumerate(model.model.layers):
        if branches:
            for j, (src, _, dst) in enumerate(points(layer)):
                src.register_forward_pre_hook(stash, with_kwargs=True)
                dst.register_forward_hook(register(2 * i + j), with_kwargs=True)
        else:
            layer.register_forward_hook(register(i), with_kwargs=True)
    return stream


def evaluate_layers(model, teacher, ids, program, separate):
    """Use disjoint calibration rows for state construction and KL checks."""
    from torch.nn.functional import kl_div

    from .executor import compact

    fit, check = ids[: 3 * len(ids) // 4], ids[3 * len(ids) // 4 + int(separate) :: 2]
    require(len(check) > 0, "Empty diagnostic slice")
    dev = model.device
    collect = "collect" in program.funcs
    branches = program("events") if "events" in program.funcs else 0
    require(type(branches) is int and branches in (0, 1), "Invalid graph event type")
    require(
        not (branches and collect) and (branches or "sample" not in program.funcs),
        "Select the corresponding observation type",
    )
    if "read" in program.funcs:
        fit, read_rows = fit[: len(ids) // 2], fit[len(ids) // 2 :]
    model.cpu()
    ref = teacher().to(dev)
    targets = [hidden(ref, row).cpu() for row in check]
    if collect:
        original = samples(ref, fit, False)
    if "read" in program.funcs:
        read_targets = [hidden(ref, row).cpu() for row in read_rows]
    ref.cpu()
    model.to(dev)
    if "layer" in program.funcs:
        n = len(model.model.layers)
        states = [0] * (2 * n if branches else n)
        if "sample" in program.funcs:
            states = paired(model, ref, fit, program)
        if collect:
            for i, (a, t) in enumerate(zip(samples(model, fit, True), original, strict=True)):
                x, y = a.float().to(dev).unbind()
                d = x.shape[1]
                state = program("collect", x, y, t[0].float().to(dev), i, n)
                states[i] = compact(state, {(), (1,), (d,), (1, d)})
        stream = attach(model, program, states, branches)
        if "read" in program.funcs:
            readout(model, read_rows, read_targets, program, stream)
    del ref
    loss = 0.0
    for row, target in zip(check, targets, strict=True):
        pred = hidden(model, row)
        for t, u in zip(target.split(64), pred.split(64), strict=True):
            a = model.lm_head(t.to(dev)).float().log_softmax(-1)
            b = model.lm_head(u).float().log_softmax(-1)
            loss += float(kl_div(b, a, log_target=True, reduction="sum"))
    return {"kl": loss / (len(check) * (ids.size(1) - 1))}
