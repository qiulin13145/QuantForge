"""Fused FP32 transform and one-code scoring. All Triton launches disable FP fusion."""

import torch
import triton
import triton.language as tl

from . import algebra, geometry, mx
from .one_code_gpu import arg512
from .recovery import Accumulate


@triton.jit
def level(k: tl.constexpr):
    mag: tl.constexpr = k % 8
    if mag < 5:
        return mag * 0.5
    elif mag == 5:
        return 3.0
    elif mag == 6:
        return 4.0
    else:
        return 6.0


@triton.jit
def tile(
    X,
    T,
    F,
    G,
    K,
    Y,
    NG: tl.constexpr,
    B: tl.constexpr,
    PERM: tl.constexpr = False,
    DECODE: tl.constexpr = False,
    SWAP: tl.constexpr = False,
):
    b = tl.program_id(0)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    i = tl.arange(0, 32)
    off = b * 1024 + i[:, None] * 32 + i[None, :]
    if SWAP:
        off = b * 1024 + i[:, None] + i[None, :] * 32
    rr = rows * 0 if DECODE else rows
    if PERM:
        a = tl.load(X + (rr[:, None] * NG + b) * 32 + i[None, :]).to(tl.float32)
    else:
        a = tl.load(X + rr[:, None] * (NG * 32) + b + i[None, :] * NG).to(tl.float32)
    t = tl.load(T + off)
    f = tl.load(F + b * 8 + i // 4)
    z = tl.dot(a, tl.trans(t), input_precision="ieee").to(tl.bfloat16).to(tl.float32)
    v = (z * f[None, :]).to(tl.bfloat16).to(tl.float32)
    mx = tl.max(tl.abs(v), 1)
    e = tl.maximum(-127, ((mx.to(tl.int32, bitcast=True) >> 23) & 255) - 129)
    s = tl.where(e == -127, 5.877471754111438e-39, ((e + 127) << 23).to(tl.float32, bitcast=True))
    r = tl.abs(v) / tl.where(mx == 0, 1.0, s)[:, None]
    m = tl.where(
        r >= 1.75,
        tl.where(r >= 3.5, tl.where(r >= 5.0, 6.0, 4.0), tl.where(r >= 2.5, 3.0, 2.0)),
        tl.where(r >= 0.75, tl.where(r >= 1.25, 1.5, 1.0), tl.where(r >= 0.25, 0.5, 0.0)),
    )
    ab = (m * s[:, None]).to(tl.int32, bitcast=True)
    q = (ab | tl.where(v < 0.0, -2147483648, 0)).to(tl.float32, bitcast=True)
    gram = tl.load(G + off)
    cross = tl.load(K + off)
    gd = tl.dot(q - v, tl.trans(gram), input_precision="ieee")
    kv = tl.dot(v, tl.trans(cross), input_precision="ieee")
    grad = gd - kv
    h = tl.load(G + b * 1024 + i * 33)
    best = tl.full((B, 32), 0.0, tl.float32)
    vals = q
    for c in tl.static_range(0, 16):
        if c != 8:
            y = s[:, None] * (level(c) if c < 8 else -level(c))
            d = y - q
            loss = (2.0 * d) * grad + (d * d) * h[None, :]
            vals = tl.where(loss < best, y, vals)
            best = tl.minimum(best, loss)
    low = tl.min(best, 1)
    win = tl.min(tl.where(low[:, None] == best, i[None, :], 32), 1)
    yout = tl.where(i[None, :] == win[:, None], vals, q)
    if DECODE:
        tl.store(Y + (rows[:, None] * NG + b) * 32 + i[None, :], yout, mask=rows[:, None] == 0)
    else:
        tl.store(Y + (rows[:, None] * NG + b) * 32 + i[None, :], yout)


@triton.jit
def lane(x, k: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        constraints="=f,f,r",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[x, tl.full((32,), k, tl.int32)],
    )


@triton.jit
def rn(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;",
        constraints="=f,f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[a, b, c],
    )


@triton.jit
def matvec(w, x):
    # CUDA 12.6 A100 batched 32x32 GEMV accumulates the even and odd lanes separately.
    ev = tl.full((32,), 0.0, tl.float32)
    od = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(0, 32, 2):
        ev = rn(tl.load(w + i * 32), lane(x, i), ev)
        od = rn(tl.load(w + (i + 1) * 32), lane(x, i + 1), od)
    return ev + od


@triton.jit
def grouped_token(X, T, F, GK, Y, NG: tl.constexpr, N: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, 32)
    a = tl.load(X + j * NG + b % NG).to(tl.float32)
    f = tl.load(F + b * 8 + j // 4)
    z = matvec(T + b * 1024 + j, a).to(tl.bfloat16).to(tl.float32)
    v = (z * f).to(tl.bfloat16).to(tl.float32)
    mx = tl.max(tl.abs(v), 0)
    e = tl.maximum(-127, ((mx.to(tl.int32, bitcast=True) >> 23) & 255) - 129)
    s = tl.where(e == -127, 5.877471754111438e-39, ((e + 127) << 23).to(tl.float32, bitcast=True))
    r = tl.abs(v) / tl.where(mx == 0.0, 1.0, s)
    m = tl.where(
        r >= 1.75,
        tl.where(r >= 3.5, tl.where(r >= 5.0, 6.0, 4.0), tl.where(r >= 2.5, 3.0, 2.0)),
        tl.where(r >= 0.75, tl.where(r >= 1.25, 1.5, 1.0), tl.where(r >= 0.25, 0.5, 0.0)),
    )
    ab = (m * s).to(tl.int32, bitcast=True)
    q = (ab | tl.where(v < 0.0, -2147483648, 0)).to(tl.float32, bitcast=True)
    gd = matvec(GK + b * 1024 + j, q - v)
    kv = matvec(GK + (N + b) * 1024 + j, v)
    grad = gd - kv
    h = tl.load(GK + b * 1024 + j * 33)
    best = tl.full((32,), 0.0, tl.float32)
    vals = q
    for c in tl.static_range(0, 16):
        if c != 8:
            y = s * (level(c) if c < 8 else -level(c))
            d = y - q
            loss = (2.0 * d) * grad + (d * d) * h
            vals = tl.where(loss < best, y, vals)
            best = tl.minimum(best, loss)
    low = tl.min(best, 0)
    win = tl.min(tl.where(low == best, j, 32), 0)
    tl.store(Y + b * 32 + j, tl.where(j == win, vals, q))


@triton.jit
def moments(X, Y, A, B):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i).to(tl.float32)
    y = tl.load(Y + i).to(tl.float32)
    u = x + y
    tl.store(A + i, u * y)
    tl.store(B + i, u * u)


@triton.jit
def correct(X, Y, A, B, OLD, OUT, BETA, H: tl.constexpr, FIRST: tl.constexpr):
    b = tl.program_id(0)
    i = b * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i).to(tl.float32)
    y = tl.load(Y + i).to(tl.float32)
    u = x + y
    j = b // (H // 1024)
    scale = tl.div_rn(tl.load(A + j), tl.maximum(tl.load(B + j), 1.0e-24))
    p = tl.load(BETA) * (y - u * scale)
    if not FIRST:
        p = tl.load(OLD + i).to(tl.float32) + p
    tl.store(OUT + i, p)


class Residual(Accumulate):
    token = False
    terminal = False
    validate = True

    def pair(self, i, j, norm, head):
        def stash(m, a):
            self.tmp[i, j] = a[0]

        def record(m, a, y):
            x = self.tmp.pop((i, j)).contiguous()
            y = y.contiguous()
            assert x.shape == y.shape and x.size(-1) % 1024 == 0
            if self.terminal and x.numel() == x.size(-1):
                self.xx.append(x)
                self.yy.append(y)
                if not self.validate:
                    return
            n = x.numel() // 1024
            old = x if i == 0 else self.values[j]
            z = torch.empty_like(x)
            if self.token and n * 1024 == x.size(-1):
                assert x.size(-1) in (4096, 5120)
                residual_token[(1,)](
                    x,
                    y,
                    old,
                    self.beta[i, j],
                    z,
                    x.size(-1),
                    i == 0,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                t = torch.empty_like(x, dtype=torch.float32)
                r = torch.empty_like(t)
                moments[(n,)](x, y, t, r, enable_fp_fusion=False)
                correct[(n,)](
                    x,
                    y,
                    t.sum(-1),
                    r.sum(-1),
                    old,
                    z,
                    self.beta[i, j],
                    x.size(-1),
                    i == 0,
                    enable_fp_fusion=False,
                )
            if self.validate:
                v = y.float()
                u = x.float() + v
                k = (u * v).sum(-1, keepdim=True) / (u * u).sum(-1, keepdim=True).clamp_min(1.0e-24)
                p = self.beta[i, j] * (v - u * k)
                ref = (p if i == 0 else old.float() + p).bfloat16()
                assert torch.equal(ref.view(torch.int16), z.view(torch.int16)), (
                    "residual",
                    i,
                    j,
                    (ref != z).sum().item(),
                )
            self.values[j] = z

        self.hooks.extend(
            (norm.register_forward_pre_hook(stash), head.register_forward_hook(record))
        )


@triton.jit
def collapse(x, N: tl.constexpr):
    u, v = tl.split(tl.trans(tl.reshape(x, (2, N))))
    return u + v


@triton.jit
def merge(x, N: tl.constexpr):
    u, v = tl.split(tl.reshape(x, (N, 2)))
    return u + v


@triton.jit
def reduction(x):
    # Reproduce the contiguous PyTorch single-row FP32 reduction on this stack.
    a = collapse(x, 256)
    b = collapse(a, 128)
    c = collapse(b, 64)
    d = collapse(c, 32)
    e = merge(d, 16)
    g = merge(e, 8)
    h = merge(g, 4)
    j = merge(h, 2)
    return tl.sum(j, 0)


@triton.jit
def residual_token(X, Y, OLD, BETA, OUT, H: tl.constexpr, FIRST: tl.constexpr):
    row = tl.program_id(0)
    X = X + row * H
    Y = Y + row * H
    BETA = BETA + row
    OUT = OUT + row * H
    i = tl.arange(0, 2048)
    x = tl.load(X + i).to(tl.float32)
    y = tl.load(Y + i).to(tl.float32)
    u = x + y
    y2 = tl.load(Y + i + 2048).to(tl.float32)
    u2 = tl.load(X + i + 2048).to(tl.float32) + y2
    ab = u * y + u2 * y2
    aa = u * u + u2 * u2
    if H > 4096:
        y3 = tl.load(Y + i + 4096, i < 1024, other=0.0).to(tl.float32)
        u3 = tl.load(X + i + 4096, i < 1024, other=0.0).to(tl.float32) + y3
        ab = ab + u3 * y3
        aa = aa + u3 * u3
    a0, a1 = tl.split(tl.reshape(ab, (1024, 2)))
    b0, b1 = tl.split(tl.reshape(aa, (1024, 2)))
    l0, l2 = tl.split(tl.reshape(a0, (512, 2)))
    l1, l3 = tl.split(tl.reshape(a1, (512, 2)))
    r0, r2 = tl.split(tl.reshape(b0, (512, 2)))
    r1, r3 = tl.split(tl.reshape(b1, (512, 2)))
    s = reduction(l0 + l1 + l2 + l3)
    t = reduction(r0 + r1 + r2 + r3)
    k = tl.div_rn(s, tl.maximum(t, 1.0e-24))
    beta = tl.load(BETA)
    p = beta * (y - u * k)
    q = beta * (y2 - u2 * k)
    if not FIRST:
        p = tl.load(OLD + i).to(tl.float32) + p
        q = tl.load(OLD + i + 2048).to(tl.float32) + q
    tl.store(OUT + i, p)
    tl.store(OUT + i + 2048, q)
    if H > 4096:
        d = beta * (y3 - u3 * k)
        if not FIRST:
            d = tl.load(OLD + i + 4096, i < 1024, other=0.0).to(tl.float32) + d
        tl.store(OUT + i + 4096, d, mask=i < 1024)


@triton.jit
def terminal_recur(P, X, Y, STEP, L: tl.constexpr, H: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    a = tl.load(P + i).to(tl.bfloat16).to(tl.float32)
    b = tl.load(P + H + i).to(tl.bfloat16).to(tl.float32)
    for r in tl.static_range(1, L):
        a = (a + tl.load(P + 2 * r * H + i)).to(tl.bfloat16).to(tl.float32)
        b = (b + tl.load(P + (2 * r + 1) * H + i)).to(tl.bfloat16).to(tl.float32)
    x = tl.load(X + i).to(tl.float32)
    z = x + a * tl.load(STEP) + b * tl.load(STEP + 1)
    tl.store(Y + i, z)


class Terminal(Residual):
    """Accumulate the two paths after the last block. Never change intermediate hidden states."""

    terminal = True

    def __init__(self, *a):
        self.xx = []
        self.yy = []
        super().__init__(*a)
        self.beta = self.beta.contiguous()

    def inject(self, m, args):
        x = args[0]
        if x.numel() != x.size(-1):
            return super().inject(m, args)
        n, h = len(self.xx), x.size(-1)
        assert (
            self.step is not None
            and h in (4096, 5120)
            and x.numel() == h
            and n == self.beta.numel()
        )
        xx, yy = torch.cat(self.xx), torch.cat(self.yy)
        self.xx.clear()
        self.yy.clear()
        p = torch.empty((n, h), device=x.device, dtype=torch.float32)
        residual_token[(n,)](xx, yy, xx, self.beta, p, h, True, num_warps=4, enable_fp_fusion=False)
        z = torch.empty_like(x)
        terminal_recur[(h // 128,)](
            p, x, z, self.step, n // 2, h, num_warps=4, enable_fp_fusion=False
        )
        if self.validate:
            truth = super().inject(m, args)[0]
            assert torch.equal(truth.view(torch.int16), z.view(torch.int16)), (
                "terminal",
                (truth != z).sum().item(),
            )
        return (z, *args[1:])


class ProjectionGroup:
    """QKV and Gate/Up each read one shared token. Reuse no quantization decisions."""

    def __init__(self, states):
        self.t = torch.cat([s["transform"] for s in states]).transpose(1, 2).contiguous()
        self.sf = torch.cat([torch.exp2(s["serb_log2"]) for s in states]).contiguous()
        self.gk = torch.cat([s[k] for k in ("G", "K") for s in states]).transpose(1, 2).contiguous()
        self.n = len(self.t)
        self.edges = torch.tensor(mx.MIDPOINTS, device=self.t.device)
        self.mag = torch.tensor(mx.MAGNITUDES, device=self.t.device)
        self.size = len(states)
        self.outputs = None

    def unaligned(self, x, start, ng):
        # Preserve the original GEMM dimensions and reduction order. Even one
        # changed FP32 rounding can flip a discrete winner at a midpoint.
        sl = slice(start, start + ng)
        t = self.t[sl].mT.contiguous()
        g = self.gk[sl].mT.contiguous()
        k = self.gk[self.n + start : self.n + start + ng].mT.contiguous()
        z = algebra.apply_activation(geometry.reorder(x), t)
        scale = self.sf[sl].repeat_interleave(4, 1).reshape(-1)
        v = (z.float() * scale).bfloat16().unflatten(-1, (-1, 32)).float()
        e = mx.strict_exponents(v)
        sf = torch.exp2(e.float())[..., None]
        q = (
            self.mag[torch.bucketize((v / sf).abs(), self.edges, right=True)]
            * torch.where(v < 0, -1.0, 1.0)
            * sf
        )
        grad = (
            torch.einsum("gij,...gj->...gi", g, q - v) - torch.einsum("gij,...gj->...gi", k, v)
        ).contiguous()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        arg512[(e.numel(),)](q, e, grad, g, out, ng, num_warps=4, enable_fp_fusion=False)
        return out

    def apply(self, x, index):
        width = x.size(-1)
        ng = width // 32
        n = x.numel() // width
        if n == 1:
            if index == 0:
                out = torch.empty((self.n, 32), device=x.device, dtype=x.dtype)
                grouped_token[(self.n,)](
                    x.contiguous(),
                    self.t,
                    self.sf,
                    self.gk,
                    out,
                    ng,
                    self.n,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
                self.outputs = out.view(self.size, *x.shape)
            y = self.outputs[index]
            if index + 1 == self.size:
                self.outputs = None
            return y
        start = index * ng
        if n % 64:
            return self.unaligned(x, start, ng)
        flat = x.reshape(n, width).contiguous()
        out = torch.empty_like(flat)
        tile[(ng, len(flat) // 64)](
            flat,
            self.t[start : start + ng],
            self.sf[start : start + ng],
            self.gk[start : start + ng],
            self.gk[self.n + start : self.n + start + ng],
            out,
            ng,
            64,
            False,
            False,
            True,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out[:n].view_as(x)


def grouped_hooks(modules, states):
    handles = []
    for names in (
        ("q_proj", "k_proj", "v_proj"),
        ("o_proj",),
        ("gate_proj", "up_proj"),
        ("down_proj",),
    ):
        group = ProjectionGroup([states[name] for name in names])
        for index, name in enumerate(names):

            def pre(mod, args, g=group, j=index):
                return (g.apply(args[0], j), *args[1:])

            handles.append(modules[name].register_forward_pre_hook(pre))
    return handles
