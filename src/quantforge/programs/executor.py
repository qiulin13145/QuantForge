"""Trusted MX boundary around editable programs. All projections share the same code."""

import hashlib

import torch

from hires import mx
from hires.layers import first_calls, forward, mods

from ..protocol import require
from .tensor import Program, baseline, changed


def relative(y, t):
    return float((y.float() - t.float()).square().sum() / t.float().square().sum().clamp_min(1e-20))


def digest(h, x):
    h.update(x.contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())


def compact(value, shapes):
    """Clone the permitted metadata so a view cannot keep a full weight or input alive."""
    if type(value) is int and value == 0:
        return 0
    if isinstance(value, tuple):
        require(
            0 < len(value) <= 4 and all(torch.is_tensor(v) for v in value),
            "Expected at most four tensors",
        )
        return tuple(compact(v, shapes) for v in value)
    require(
        torch.is_tensor(value)
        and tuple(value.shape) in shapes
        and bool(torch.isfinite(value).all()),
        "Invalid auxiliary tensor",
    )
    return value.contiguous().clone()


def branch(program, y, target):
    state = compact(program("calibrate", y, target), {(), (1,), (y.shape[1],), (1, y.shape[1])})

    def apply(value):
        flat = value.reshape(-1, value.size(-1)).float()
        result = program("recover", flat, state)
        require(
            torch.is_tensor(result)
            and result.shape == flat.shape
            and bool(torch.isfinite(result).all()),
            "Invalid recovery output",
        )
        return result.reshape_as(value).to(value.dtype)

    return apply, state


def tensors(state):
    if isinstance(state, tuple):
        return state
    return (state,) if torch.is_tensor(state) else ()


def project(program, weight, x):
    """Return the installed W4 matrix and the matching input function, with no BF16 bypass."""
    w = weight.float()
    t = program("transform", x.float(), w)
    order = None
    if isinstance(t, tuple):
        order, t = t
        require(
            torch.is_tensor(order)
            and order.dtype == torch.long
            and torch.equal(order.sort().values, torch.arange(w.size(1), device=x.device)),
            "Invalid column permutation",
        )
        order = order.clone()
        x = x.index_select(-1, order)
        w = w.index_select(-1, order)
    if isinstance(t, int) and t == 0:
        t = None
        z = x.float()
    else:
        require(
            isinstance(t, torch.Tensor) and t.shape == (w.size(1) // 32, 32, 32),
            "Expected one transform per block",
        )
        t = t.float().contiguous()
        inv = torch.linalg.inv(t)
        require(bool(torch.isfinite(inv).all()), "Nonfinite inverse")
        z = program.ops["block_apply"](x, t).bfloat16().float()
        w = program.ops["block_apply"](w, inv.mT)
    q, c, e = program("reconstruct", z, w)
    require(
        q.shape == w.shape and c.shape == w.shape and e.shape == (w.size(0), w.size(1) // 32),
        "Incorrect weight shape",
    )
    require(
        c.dtype == torch.uint8 and e.dtype == torch.int16 and q.dtype == torch.bfloat16,
        "Invalid W4 representation",
    )
    require(bool((c <= 15).all() & (e.int().abs() <= 127).all()), "Out-of-range W4")
    decoded = mx.decode_codes(c.unflatten(-1, (-1, 32)), e).reshape_as(w).bfloat16()
    require(torch.equal(q, decoded) and bool(torch.isfinite(decoded).all()), "Non-lattice W4")
    d = w.size(1)
    state = compact(
        program("statistics", z, w, decoded.float()), {(d,), (d // 32, 32), (d // 32, 32, 32)}
    )

    def encode(a):
        shape = a.shape
        a = a.reshape(-1, shape[-1])
        if order is not None:
            a = a.index_select(-1, order)
        if t is not None:
            a = program.ops["block_apply"](a, t).bfloat16()
        v = program("activate", a.float(), state)
        require(isinstance(v, torch.Tensor) and v.shape == a.shape, "Invalid A4 shape")
        b = v.float().unflatten(-1, (-1, 32))
        exponent = mx.strict_exponents(a.unflatten(-1, (-1, 32)))
        clean = mx.decode_codes(mx.nearest_codes(b, exponent), exponent)
        require(
            torch.equal(b, clean) and bool(torch.isfinite(clean).all()),
            "Off-grid activation or changed exponent",
        )
        return clean.reshape(shape).bfloat16()

    return decoded, encode, (w, z, c, e, t, order, *tensors(state))


def diagnostics(program, w, x):
    q, activate, (v, z, *_) = project(program, w, x)
    y = activate(x)
    out = y.float() @ q.float().T
    ref = x.float() @ w.float().T
    restore, _ = branch(program, out, ref)
    recovered = restore(out)
    return {
        "mse": relative(recovered, ref),
        "weight_mse": relative(q, v),
        "activation_mse": relative(y, z),
        "recovery_norm": relative(recovered, out),
    }


@torch.no_grad()
def local_slice(model, ids, device, layer_index, role, separate):
    """Use a fixed, disjoint slice of calibration rows for independently requested probes."""
    x = ids[1 if separate else 0][:256].unsqueeze(0)
    calls = first_calls(model.to(device), x, device)
    for i, layer in enumerate(model.model.layers):
        calls, raw = forward(layer, calls, i == layer_index)
        if i == layer_index:
            return mods(layer)[role].weight.detach(), raw[role].to(device)
    raise ValueError("Unknown diagnostic layer")


@torch.no_grad()
def install(model, ids, source, device):
    """Calibrate every decoder projection on the propagated quantized prefix."""
    program = Program(source)
    recovery_enabled = bool(changed(baseline("gptq"), source) & {"recover", "calibrate"})
    calls = first_calls(model.to(device), ids, device)
    model.cpu()
    h = hashlib.sha256()
    for layer in model.model.layers:
        layer.to(device)
        _, raw = forward(layer, calls, True)
        for role, p in mods(layer).items():
            x = raw.pop(role).to(device)
            q, activate, parts = project(program, p.weight, x)
            for v in parts[2:]:
                if v is not None:
                    digest(h, v)
            if recovery_enabled and role in ("o_proj", "down_proj"):
                # Fixed uniform sampling across calibration windows. No held-out data.
                samples = x[:: max(1, len(x) // 2048)]
                apply, aux = branch(
                    program,
                    activate(samples).float() @ q.float().T,
                    samples.float() @ p.weight.float().T,
                )
                for v in tensors(aux):
                    digest(h, v)

                def correct(mod, args, output, fn=apply):
                    return fn(output)

                p.register_forward_hook(correct)
                del samples, aux, apply
            p.weight.copy_(q)

            def pre(mod, args, fn=activate):
                return (fn(args[0]), *args[1:])

            p.register_forward_pre_hook(pre)
            del parts, x, q
        calls, _ = forward(layer, calls)
        layer.cpu()
    del calls
    model.to(device)
    return h.hexdigest()
