"""Trusted MX boundary around editable programs. All projections share the same code."""

import hashlib

import torch

from hires import geometry, mx
from hires.layers import first_calls, forward, mods

from ..protocol import require
from .tensor import Program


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

    return recovery_hook(program, state), state


def recovery_hook(program, state):
    def apply(value):
        flat = value.reshape(-1, value.size(-1)).float()
        result = program.online("recover", (flat,), state)
        require(
            torch.is_tensor(result)
            and result.shape == flat.shape
            and bool(torch.isfinite(result).all()),
            "Invalid recovery output",
        )
        out = result.reshape_as(value).to(value.dtype)
        require(bool(torch.isfinite(out).all()), "Recovery overflows deployed dtype")
        return out

    return apply


def tensors(state):
    if isinstance(state, tuple):
        return state
    return (state,) if torch.is_tensor(state) else ()


def project(program, weight, x):
    """Return the installed W4 matrix and the matching input function, with no BF16 bypass."""
    w = weight.float()
    t = program("transform", x.float(), w)
    order = None
    scale = inv = None
    if isinstance(t, tuple):
        if len(t) == 4:
            order, t, inv, log2 = t
            require(
                torch.is_tensor(t) and torch.is_tensor(inv),
                "A scaled transform requires a matrix and its inverse",
            )
            require(log2.shape == (w.size(1) // 32, 8) and torch.isfinite(log2).all(), "Bad scale")
            scale = log2.float().exp2().repeat_interleave(4, 1).flatten()
            require(bool(torch.isfinite(scale).all() and (scale > 0).all()), "Invalid scale")
        else:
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
        t = t.float().clone(memory_format=torch.contiguous_format)
        inv = torch.linalg.inv(t) if inv is None else inv.float()
        require(bool(torch.isfinite(inv).all()), "Nonfinite inverse")
        require(inv.shape == t.shape, "Wrong inverse shape")
        identity = torch.eye(32, device=x.device)
        residual = max(float((a @ b - identity).abs().max()) for a, b in ((t, inv), (inv, t)))
        require(residual <= 1e-4, "Inverse consistency failure")
        program.trace["inverse_error"] = residual
        if scale is None:
            z = program.ops["block_apply"](x, t).bfloat16().float()
            w = program.ops["block_apply"](w, inv.mT)
        else:
            z0 = torch.cat([geometry.ms.apply_activation(u, t) for u in x.split(8192)])
            w0 = geometry.ms.apply_weight(w, inv)
            for rule, one in (("nearest", False), ("one", True)):
                loss = geometry.trial_loss
                # Independent sample, fixed pre-diagonal reference. Never reuse the A4 predicate.
                sample = z0[: min(256, len(z0))]
                delta = loss(w0, sample, log2, one) - loss(w0, sample, torch.zeros_like(log2), one)
                program.trace["diagonal_" + rule + "_increase"] = float(delta.max())
            z = torch.cat([(u.float() * scale).bfloat16() for u in z0.split(8192)])
            w = w0.float() / scale
            del w0, z0
    require(bool(torch.isfinite(w).all() and torch.isfinite(z).all()), "Nonfinite chart")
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

    encode = activation_hook(program, state, t, order, scale)
    return decoded, encode, (w, z, c, e, t, order, *tensors(state), scale)


def activation_hook(program, state, t, order, scale):
    def view(a):
        shape = a.shape
        a = a.reshape(-1, shape[-1])
        if order is not None:
            a = a.index_select(-1, order)
        if t is not None:
            a = (
                geometry.ms.apply_activation(a, t)
                if scale is not None
                else program.ops["block_apply"](a, t).bfloat16()
            )
            if scale is not None:
                a = (a.float() * scale).bfloat16()
        return a.reshape(shape)

    def encode(a):
        shape = a.shape
        a = view(a).reshape(-1, shape[-1])
        v = program.online("activate", (a.float(),), state)
        require(isinstance(v, torch.Tensor) and v.shape == a.shape, "Invalid A4 shape")
        b = v.float().unflatten(-1, (-1, 32))
        exponent = mx.strict_exponents(a.unflatten(-1, (-1, 32)))
        clean = mx.decode_codes(mx.nearest_codes(b, exponent), exponent)
        require(
            torch.equal(b, clean) and bool(torch.isfinite(clean).all()),
            "Off-grid activation or changed exponent",
        )
        return clean.reshape(shape).bfloat16()

    encode.view = view
    encode.operands = (state, t, order, scale)
    return encode


def calibrate(program, w, x, q, encode, role):
    if role not in ("o_proj", "down_proj"):
        return None, 0
    sample = x[:: max(1, len(x) // 2048)]
    y = torch.nn.functional.linear(encode(sample).to(w.dtype), q.to(w.dtype))
    target = torch.nn.functional.linear(sample.to(w.dtype), w)
    return branch(program, y.float(), target.float())


def measure(w, x, q, encode, v, restore, trace, arm="joint"):
    """Same-layer inputs are captured after installing all preceding operations."""

    def mat(a, b):
        return torch.nn.functional.linear(a.to(w.dtype), b.to(w.dtype))

    a = encode(x).float()
    z = encode.view(x).float()
    ref = mat(x, w)
    require(arm in ("joint", "a_only", "w_only"), "Unknown control")
    if arm == "w_only":
        a = z
    if arm == "a_only":
        q = v
    out = mat(a, q)
    recovered = restore(out) if restore else out
    nearest = mx.strict(z).float()
    # Sample token/block pairs, not 256 token means. Compare directly in FP64.
    n = z.numel() // 32
    idx = torch.linspace(0, n - 1, min(256, n), device=x.device).long()
    group = idx % (z.size(1) // 32)

    def output(a, b):
        return torch.bmm(
            a.reshape(-1, 1, 32)[idx].double(),
            b.unflatten(1, (-1, 32)).permute(1, 2, 0)[group].double(),
        )

    base = output(z, v.bfloat16())

    def loss(a):
        return (output(a, q) - base).square().sum(-1)

    delta = loss(a) - loss(nearest)
    metrics = {
        "mse": relative(recovered, ref),
        "weight_mse": relative(q, v),
        "activation_mse": relative(a, z),
        "recovery_norm": relative(recovered, out),
        "max_block_increase": float(delta.max()),
        "blocks": len(idx),
        "block_violations": int((delta > 1e-7).sum()),
        "code_changes": int((a != nearest).reshape(-1, 32).sum(-1).max()),
        "inverse_error": 0.0,
        **trace,
    }
    if arm != "joint":
        for name in ("code_changes", "max_block_increase", "block_violations", "blocks"):
            metrics.pop(name)
    payload = hashlib.sha256()
    for operand in (a, out, recovered):
        digest(payload, operand)
    metrics["sample_digest"] = payload.hexdigest()
    return metrics


def diagnostics(program, w, x, role="o_proj"):
    q, encode, parts = project(program, w, x)
    restore, _ = calibrate(program, w, x, q, encode, role)
    return measure(w, x[:256], q, encode, parts[0], restore, program.trace)


@torch.no_grad()
def install(
    model,
    ids,
    source,
    device,
    *,
    teacher=None,
    site=None,
    kind="F",
    prefix=None,
    arm="joint",
    report=None,
    snapshot=None,
    global_measure=False,
):
    """F measures all installed sites. Local C/P use the primary prefix up to the requested site."""
    from .terminal import check_distribution, install_terminal

    width = ids.size(1)
    program = Program(source, width)
    terminal = "finalize" in program.funcs
    local = kind in ("C", "P") and not global_measure
    require(
        not global_measure or arm == "joint",
        "Local precision controls cannot score global observables",
    )
    require(arm == "joint" or kind == "C", "Precision controls cannot be scored")

    lead = Program(prefix, width) if local and prefix and prefix != source else program

    def scheduling(fn):
        flag = fn("schedule") if "schedule" in fn.funcs else 0
        require(type(flag) is int and flag in (0, 1), "Invalid recapture schedule")
        return flag

    lead_flag = scheduling(lead)
    recapture = scheduling(program)
    site = site or {"layer": 0, "projection": "q_proj"}
    index, role = site["layer"], site["projection"]
    require(
        0 <= index < len(model.model.layers) and role in mods(model.model.layers[index]),
        "Unknown diagnostic site",
    )
    target = f"{index}.{role}"
    from .cache import Snapshot

    cache = Snapshot(snapshot, source) if snapshot and kind in ("F", "G") else None
    reuse = cache and cache.hit
    calls = [] if reuse else first_calls(model.to(device), ids, device)
    model.cpu()
    h = hashlib.sha256()
    profile = {}
    trace = {}
    if reuse:
        profile = cache.info["profile"]
        trace = cache.info["trace"]
    for i, layer in enumerate(model.model.layers):
        layer.to(device)
        if reuse:
            data = cache.get(i, device)
            for name, p in mods(layer).items():
                packed, e, operands, aux = data.pop(name)
                c = torch.stack((packed & 15, packed >> 4), -1).reshape(*e.shape, 32)
                p.weight.copy_(mx.decode_codes(c, e.short() - 127).reshape_as(p.weight))
                fn = activation_hook(program, *operands)
                p.register_forward_pre_hook(lambda m, a, fn=fn: (fn(a[0]), *a[1:]))
                if name in ("o_proj", "down_proj"):
                    restore = recovery_hook(program, aux)
                    p.register_forward_hook(lambda m, a, y, fn=restore: fn(y))
            layer.cpu()
            continue
        saved = {}
        _, raw = forward(layer, calls, True)
        hooks = []
        for name, p in mods(layer).items():
            if name == "gate_proj" and (recapture if not local or i == index else lead_flag):
                # The attention hooks are now installed. Refit MLP from the new student states.
                _, after = forward(layer, calls, True)
                raw = {k: after[k] for k in ("gate_proj", "up_proj", "down_proj")}
                del after
            key = f"{i}.{name}"
            fn = program if not local or key == target else lead
            fn.trace.clear()
            before = fn.calls.copy()
            x = raw.pop(name).to(device)
            q, activate, parts = project(fn, p.weight, x)
            restore, aux = calibrate(fn, p.weight, x, q, activate, name)
            if not local or key == target:
                trace[key] = {k: v - before[k] for k, v in fn.calls.items() if v > before[k]}
                if "schedule" in fn.funcs:
                    trace[key]["schedule"] = 1

                # Retain only this layer's references until the measured window has run.
                original = p.weight.detach().to("cpu", copy=True)
                transformed = parts[0].cpu()
                recorded = fn.trace.copy()
                counter = [0]

                def sample(
                    m,
                    args,
                    k=key,
                    w=original,
                    v=transformed,
                    enc=activate,
                    restore=restore,
                    info=recorded,
                    seen=counter,
                ):
                    seen[0] += 1
                    if seen[0] != (2 if kind == "P" else 1):
                        return
                    a = args[0].reshape(-1, args[0].size(-1))[:256]
                    profile[k] = measure(
                        w.to(a.device),
                        a,
                        m.weight,
                        enc,
                        v.to(a.device),
                        restore,
                        info,
                        arm if k == target else "joint",
                    )
                    trace[k]["activate"] = 1
                    if restore:
                        trace[k]["recover"] = 1

                hooks.append(p.register_forward_pre_hook(sample, prepend=True))
                del sample, original, transformed
            if cache:
                from hires.layers import to_cpu
                from hires.quantize import pack

                encoded = pack(q, parts[2], parts[3])
                saved[name] = to_cpu((encoded["packed"], encoded["e8m0"], activate.operands, aux))
            for v in (*parts[2:], *tensors(aux)):
                if v is not None:
                    digest(h, v)
            if restore:

                def correct(mod, args, output, fn=restore):
                    return fn(output)

                p.register_forward_hook(correct)
            p.weight.copy_(q)

            def pre(mod, args, fn=activate):
                return (fn(args[0]), *args[1:])

            p.register_forward_pre_hook(pre)
            del parts, x, q
        if cache:
            cache.put(i, saved)
        last = local and i == index
        calls, _ = forward(layer, calls[:2] if last else calls)
        for hook in hooks:
            hook.remove()
        layer.cpu()
        if last:
            break
    del calls
    static = cache.info["sha"] if reuse else h.hexdigest()
    if cache and not reuse:
        cache.finish(profile, trace, static)
    h = hashlib.sha256(static.encode())
    if not local:
        model.to(device)
    if terminal and not local:
        require(teacher is not None, "Terminal programs require a calibration teacher")
        beta, step, global_metrics = install_terminal(model, teacher(), ids, program, kind == "P")
        digest(h, beta)
        digest(h, step)
        model.quantforge_terminal = (beta, step)
        from .tensor import TERMINAL

        for k, entry in profile.items():
            entry.update(global_metrics)
            trace[k].update({name: program.calls[name] for name in TERMINAL})
    elif teacher is not None and not local and (kind == "F" or global_measure):
        n = len(ids) // 4
        from hires import recovery

        model.cpu()
        ref = teacher().to(device)
        targets = [recovery.representation(ref, row).cpu() for row in ids[3 * n :]]
        del ref
        model.to(device)
        summary = check_distribution(model, ids[3 * n :], targets, kind == "P")
        for value in profile.values():
            value.update(summary)
    for name in sorted(profile):
        h.update(profile[name]["sample_digest"].encode())
    if report is not None:
        measured = hashlib.sha256()
        for site_name in sorted(profile):
            measured.update(profile[site_name]["sample_digest"].encode())
        report.update(
            metrics=profile[target], calls=trace[target], site=target, behavior=measured.hexdigest()
        )
        if not local:
            report.update(profile=profile, invocations=trace)
    return h.hexdigest()
