"""Keep the frozen torch block gradient. Fuse exhaustive legal-code scoring only."""

import torch
import triton
import triton.language as tl


@triton.jit
def arg512(Q, E, GRAD, G, OUT, NG: tl.constexpr):
    b = tl.program_id(0)
    a = tl.arange(0, 512)
    j = a // 16
    c = a % 16
    mag = c % 8
    v = tl.where(
        mag < 4,
        mag * 0.5,
        tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))),
    )
    e = tl.load(E + b).to(tl.int32)
    scale = tl.exp2(e.to(tl.float32))
    val = tl.where(c < 8, v, -v) * scale
    base = tl.load(Q + b * 32 + j)
    d = val - base
    h = tl.load(G + b % NG * 1024 + j * 33)
    g = tl.load(GRAD + b * 32 + j)
    loss = (2.0 * d) * g + (d * d) * h
    best = tl.min(loss, axis=0)
    win = tl.min(tl.where(loss == best, a, 512), axis=0)
    site = win // 16
    # Select the exact signed value (including negative zero).
    valbits = val.to(tl.int32, bitcast=True)
    keep = tl.max(tl.where(a == win, valbits, -2147483648), axis=0)
    k = tl.arange(0, 32)
    y = tl.where(
        (k == site) & (best < 0.0), keep.to(tl.float32, bitcast=True), tl.load(Q + b * 32 + k)
    )
    tl.store(OUT + b * 32 + k, y)


def fast(x, api, meta):
    u = x.reshape(*x.shape[:-1], -1, 32)
    e = api.strict_exponents(u)
    q = api.decode_codes(api.nearest_codes(u, e), e)
    z = u.float()
    g = (
        torch.einsum("gij,...gj->...gi", meta["G"], q - z)
        - torch.einsum("gij,...gj->...gi", meta["K"], z)
    ).contiguous()
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    arg512[(e.numel(),)](
        q, e, g, meta["G"], out, x.shape[-1] // 32, num_warps=4, enable_fp_fusion=False
    )
    return out
