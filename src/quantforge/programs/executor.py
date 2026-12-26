"""Trusted MX boundary around editable programs. All projections share the same code."""

import hashlib

import torch

from _mxcore import mx
from _mxcore.layers import first_calls, forward, mods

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


def tensors(state):
    if isinstance(state, tuple):
        return state
    return (state,) if torch.is_tensor(state) else ()


def chart(program, x, w, t):
    if type(t) is int and t == 0:
        return x.float(), w, None, 0.0
    require(
        torch.is_tensor(t) and t.shape == (w.size(1) // 32, 32, 32), "Expected one matrix per block"
    )
    t = t.float().contiguous().clone()
    inv = torch.linalg.inv(t)
    require(bool(torch.isfinite(inv).all()), "Nonfinite inverse")
    eye = torch.eye(32, device=w.device)
    gap = max(float((a @ b - eye).abs().max()) for a, b in ((t, inv), (inv, t)))
    require(gap <= 1e-4, "Inverse consistency failure")
    apply = program.ops["block_apply"]
    return apply(x, t).bfloat16().float(), apply(w, inv.mT), t, gap


def trial_check(program, x, w, z, v):
    """Compare two coordinate systems on a common block-output reference.
    Re-encode both operands for both trials, independently of final GPTQ."""
    n = w.size(1) // 32
    ix = torch.linspace(0, n - 1, min(n, 256), device=w.device).long()

    def blocks(a):
        return a.reshape(-1, n, 32).transpose(0, 1).index_select(0, ix).double()

    def product(a, b):
        return a.mT @ b

    def trace(a, b):
        return (a * b).sum((-2, -1))

    orig = blocks(w)
    xx = product(orig, orig)

    def loss(inputs, weight):
        q = mx.strict(weight).bfloat16().float()
        state = auxiliary(program, inputs, weight, q)
        trial = blocks(q)
        qq = product(trial, trial)
        qx = product(trial, orig)
        risk = 0.0
        norm = 0.0
        for a, b in zip(inputs.split(128), x.split(128), strict=True):
            decoded = activation_hook(program, state, None, None)(a)
            u, t = blocks(decoded), blocks(b)
            ref = trace(xx, product(t, t))
            risk = risk + ref + trace(qq, product(u, u)) - 2 * trace(qx, product(u, t))
            norm = norm + ref
        return risk / norm.clamp_min(torch.finfo(torch.float64).tiny)

    delta = loss(z, v) - loss(x, w)
    require(bool(torch.isfinite(delta).all()), "Nonfinite map trial")
    return {
        "map_blocks": len(ix),
        "map_violations": int((delta > 0).sum()),
        "max_map_increase": float(delta.max()),
    }


def auxiliary(program, z, w, q):
    if "statistics" not in program.funcs:
        return 0
    d = w.size(1)
    return compact(program("statistics", z, w, q.float()), {(d,), (d // 32, 32), (d // 32, 32, 32)})


def project(program, weight, x, *, check_map=False):
    """Return the installed W4 matrix and the matching input function, with no BF16 bypass."""
    w = weight.float()
    t = program("transform", x.float(), w) if "transform" in program.funcs else 0
    order = None
    if isinstance(t, tuple):
        require(len(t) == 2, "Return a permutation and a block matrix")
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
    prefix, prefix_gap = None, 0.0
    grouped_x, grouped_w = x, w
    if isinstance(t, tuple):
        prefix, t = t
        x, w, prefix, prefix_gap = chart(program, x, w, prefix)
    z, v, t, gap = chart(program, x, w, t)
    program.trace["inverse_error"] = max(prefix_gap, gap)
    if check_map and "transform" in program.funcs:
        # The map probe covers the entire chain in a fixed grouping. In particular,
        # appending an identity must never hide a harmful preceding operation.
        program.trace.update(trial_check(program, grouped_x, grouped_w, z, v))
        if prefix is not None and t is not None:
            suffix = trial_check(program, x, w, z, v)
            program.trace.update({"last_" + k: value for k, value in suffix.items()})
    w = v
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
    state = auxiliary(program, z, w, decoded)
    encode = activation_hook(program, state, t, order, prefix)
    return decoded, encode, (w, z, c, e, t, order, prefix, *tensors(state))


def activation_hook(program, state, t, order, prefix=None):
    def view(a):
        shape = a.shape
        a = a.reshape(-1, shape[-1])
        if order is not None:
            a = a.index_select(-1, order)
        if prefix is not None:
            a = program.ops["block_apply"](a, prefix).bfloat16()
        if t is not None:
            a = program.ops["block_apply"](a, t).bfloat16()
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
    encode.operands = (state, t, order, prefix)
    return encode


def measure(w, x, q, encode, v, trace, arm="joint"):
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
        "mse": relative(out, ref),
        "weight_mse": relative(q, v),
        "activation_mse": relative(a, z),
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
    for operand in (a, out):
        digest(payload, operand)
    metrics["sample_digest"] = payload.hexdigest()
    return metrics


def diagnostics(program, w, x, role="o_proj"):
    q, encode, parts = project(program, w, x, check_map=True)
    return measure(w, x[:256], q, encode, parts[0], program.trace)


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
    from .evaluation import evaluate_layers
    from .tensor import LAYER

    width = ids.size(1)
    program = Program(source, width)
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
                packed, e, operands = data.pop(name)
                c = torch.stack((packed & 15, packed >> 4), -1).reshape(*e.shape, 32)
                p.weight.copy_(mx.decode_codes(c, e.short() - 127).reshape_as(p.weight))
                fn = activation_hook(program, *operands)
                p.register_forward_pre_hook(lambda m, a, fn=fn: (fn(a[0]), *a[1:]))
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
            q, activate, parts = project(fn, p.weight, x, check_map=kind == "P" and key == target)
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
                        info,
                        arm if k == target else "joint",
                    )
                    trace[k]["activate"] = 1

                hooks.append(p.register_forward_pre_hook(sample, prepend=True))
                del sample, original, transformed
            if cache:
                from _mxcore.io import pack
                from _mxcore.layers import to_cpu

                encoded = pack(q, parts[2], parts[3])
                saved[name] = to_cpu((encoded["packed"], encoded["e8m0"], activate.operands))
            for v in parts[2:]:
                if v is not None:
                    digest(h, v)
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
    if not local and (
        "layer" in program.funcs or (teacher is not None and (kind == "F" or global_measure))
    ):
        require(teacher is not None, "Global measurements require a teacher")
        summary = evaluate_layers(model, teacher, ids, program, kind == "P")
        for k in profile:
            profile[k].update(summary)
            trace[k].update({name: program.calls[name] for name in LAYER if name in program.funcs})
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
