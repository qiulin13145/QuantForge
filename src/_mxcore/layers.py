"""Capture and propagate decoder inputs without materializing model-wide activations."""

import torch


def mods(layer):
    m = {n: getattr(layer.self_attn, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")}
    m.update({n: getattr(layer.mlp, n) for n in ("gate_proj", "up_proj", "down_proj")})
    return m


def to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, tuple):
        return tuple(to_cpu(y) for y in x)
    if isinstance(x, list):
        return [to_cpu(y) for y in x]
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    return x


def to_dev(x, d):
    if torch.is_tensor(x):
        return x.to(d)
    if isinstance(x, tuple):
        return tuple(to_dev(y, d) for y in x)
    if isinstance(x, list):
        return [to_dev(y, d) for y in x]
    if isinstance(x, dict):
        return {k: to_dev(v, d) for k, v in x.items()}
    return x


def out_hidden(x):
    return (
        x[0]
        if isinstance(x, tuple)
        else x.last_hidden_state
        if hasattr(x, "last_hidden_state")
        else x
    )


def replace_hidden(args, kwargs, h):
    if args:
        return (h, *args[1:]), kwargs
    q = dict(kwargs)
    q["hidden_states"] = h
    return args, q


def first_calls(model, ids, dev):
    calls = []

    class Stop(Exception):
        pass

    for row in ids:
        got = {}

        def hk(_m, a, k, got=got):
            got.update(args=a, kwargs=k)
            raise Stop

        h = model.model.layers[0].register_forward_pre_hook(hk, with_kwargs=True)
        try:
            try:
                model(row[None].to(dev), use_cache=False)
            except Stop:
                pass
        finally:
            h.remove()
        calls.append((to_cpu(got["args"]), to_cpu(got["kwargs"])))
    return calls


def forward(layer, calls, collect=False):
    dev = next(layer.parameters()).device
    raw = {}
    hooks = []
    if collect:
        for name, m in mods(layer).items():
            if name in ("k_proj", "v_proj", "up_proj"):
                continue
            raw[name] = []

            def pre(m, args, name=name):
                raw[name].append(args[0].reshape(-1, args[0].shape[-1]).detach().cpu())

            hooks.append(m.register_forward_pre_hook(pre))
    updated = []
    for args, kwargs in calls:
        y = layer(*to_dev(args, dev), **to_dev(kwargs, dev))
        updated.append(replace_hidden(args, kwargs, out_hidden(y).detach().cpu().bfloat16()))
    for h in hooks:
        h.remove()
    raw = {k: torch.cat(v) for k, v in raw.items()}
    if collect:
        raw["k_proj"] = raw["v_proj"] = raw["q_proj"]
        raw["up_proj"] = raw["gate_proj"]
    return updated, raw
