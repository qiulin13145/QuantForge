"""Bidirectional, volume-preserving shear fit across two calibration folds."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from . import algebra as shared

BLOCK = 32
ABS = 2.0**-30
RADIUS = 1.0 / 8.0
INVERSE_LIMIT = 2.0**-18

hadamard32 = shared.hadamard32
apply_activation = shared.apply_activation
apply_weight = shared.apply_weight


@dataclass
class BuildResult:
    t: torch.Tensor
    ti: torch.Tensor


def solve_bidir(c: torch.Tensor, h: torch.Tensor, kx: torch.Tensor, kw: torch.Tensor):
    """Solve symmetric and antisymmetric perturbations under fold and ownership uncertainty."""
    if c.ndim != 4 or c.shape[0] != 2 or c.shape[-2:] != (BLOCK, BLOCK):
        raise ValueError("fold matrices must have shape [2,B,32,32]")
    blocks = c.shape[1]
    diag_h = torch.diagonal(h, dim1=-2, dim2=-1)
    diag_c = torch.diagonal(c, dim1=-2, dim2=-1)
    hbar = diag_h.mean(-1)
    cbar = diag_c.mean(-1)
    a = diag_h[..., :, None] * kx
    b = -diag_c[..., None, :] * kw
    p = a + b
    q = (2.0 + 2.0**-8) * diag_h[..., :, None] * diag_c[..., None, :] + ABS * hbar[
        ..., None, None
    ] * cbar[..., None, None]

    tri = torch.triu_indices(BLOCK, BLOCK, offset=1, device=c.device)
    ii, jj = tri[0], tri[1]
    root2 = math.sqrt(2.0)

    def pair_modes(z):
        zij = z[..., ii, jj]
        zji = z[..., jj, ii]
        return torch.stack(((zij + zji) / root2, (zij - zji) / root2), dim=-1)

    pm = pair_modes(p)
    am = pair_modes(a)
    bm = pair_modes(b)
    pmean = pm.mean(0)
    amean = am.mean(0)
    bmean = bm.mean(0)
    delta_fold = (pm[0] - pm[1]).abs() / 2.0
    delta_own = (amean.abs() + bmean.abs() - (amean + bmean).abs()) / 2.0
    delta_carrier = torch.zeros_like(delta_fold)
    delta_carrier[..., 1] = (pmean[..., 1].abs() - pmean[..., 0].abs()).clamp_min(0.0)
    delta = delta_fold + delta_own + delta_carrier

    off = ~torch.eye(BLOCK, dtype=torch.bool, device=c.device)
    qbar = q[..., off].sum((0, -1)) / (2.0 * BLOCK * (BLOCK - 1))
    qhat = 1.0 + 0.25 * (q[0, :, ii, jj] + q[0, :, jj, ii] + q[1, :, ii, jj] + q[1, :, jj, ii]) / (
        qbar[:, None] + ABS
    )
    scale = (qbar[:, None] + ABS) * torch.sqrt(qhat)
    target = pmean / scale[..., None]
    threshold = delta / scale[..., None]
    soft = torch.sign(target) * (target.abs() - threshold).clamp_min(0.0)
    flat = soft.reshape(blocks, -1)
    norm = torch.linalg.vector_norm(flat, dim=-1)
    factor = torch.where(norm <= RADIUS, torch.ones_like(norm), RADIUS / norm)
    v = soft * factor[:, None, None]
    vs, vn = v[..., 0], v[..., 1]
    denom = torch.sqrt(2.0 * qhat)
    kij = (vs + vn) / denom
    kji = (vs - vn) / denom
    k = torch.zeros((blocks, BLOCK, BLOCK), dtype=c.dtype, device=c.device)
    k[:, ii, jj] = kij
    k[:, jj, ii] = kji

    eye = torch.eye(BLOCK, dtype=c.dtype, device=c.device).expand(blocks, -1, -1)
    g0 = eye + k
    sign, logabsdet = torch.linalg.slogdet(g0)
    if bool((sign <= 0).any()):
        raise RuntimeError("NUMERICAL_CLOSED: nonpositive det(I+K)")
    rootdet = torch.exp(logabsdet / BLOCK)
    g = g0 / rootdet[:, None, None]
    gi = rootdet[:, None, None] * torch.linalg.solve(g0, eye)

    return g, gi


def build_transform(
    x_cpu: torch.Tensor,
    w: torch.Tensor,
    strict_fn: Callable,
    device,
    chunk: int = 2048,
) -> BuildResult:
    a_clean, b_clean, _, _ = shared.clean_grams(x_cpu, w, device)
    p0, p0i, _, _ = shared.anchor_from_grams(a_clean, b_clean)
    p0 = shared.spd_pow(p0, 0.75)
    p0i = shared.spd_pow(p0i, 0.75)
    blocks = p0.shape[0]
    r = hadamard32(device=device)
    if x_cpu.shape[0] % chunk or x_cpu.shape[0] < 2 * chunk:
        raise RuntimeError("activation rows do not preserve exact sequence folds")

    c = torch.zeros((2, blocks, BLOCK, BLOCK), dtype=torch.float64, device=device)
    kx = torch.zeros_like(c)
    counts = torch.zeros(2, dtype=torch.float64, device=device)
    for sequence_index, raw in enumerate(x_cpu.split(chunk)):
        fold = sequence_index & 1
        xb = raw.to(device).double().reshape(-1, blocks, BLOCK)
        y = torch.einsum("nbi,bji->nbj", xb, p0)
        z = torch.einsum("nbi,ji->nbj", y, r)
        ex = torch.einsum("nbi,ij->nbj", strict_fn(z.float()).double() - z, r)
        c[fold] += torch.einsum("nbi,nbj->bij", y, y)
        kx[fold] += torch.einsum("nbi,nbj->bij", ex, y)
        counts[fold] += y.shape[0]
    c /= counts[:, None, None, None]
    kx /= counts[:, None, None, None]

    wb = w.to(device).double().reshape(w.shape[0], blocks, BLOCK)
    v = torch.einsum("mbi,bij->mbj", wb, p0i)
    u = torch.einsum("mbi,ji->mbj", v, r)
    ew = torch.einsum("mbi,ij->mbj", strict_fn(u.float()).double() - u, r)
    h = torch.stack(
        [torch.einsum("mbi,mbj->bij", v[f::2], v[f::2]) / v[f::2].shape[0] for f in (0, 1)]
    )
    kw = torch.stack(
        [torch.einsum("mbi,mbj->bij", v[f::2], ew[f::2]) / v[f::2].shape[0] for f in (0, 1)]
    )
    g, gi = solve_bidir(c, h, kx, kw)
    t = r @ g @ p0
    ti = p0i @ gi @ r.T
    eye = torch.eye(BLOCK, dtype=torch.float64, device=device)
    inv = float((t @ ti - eye).abs().max())
    if not torch.isfinite(t).all() or not torch.isfinite(ti).all() or inv > INVERSE_LIMIT:
        raise RuntimeError("NUMERICAL_CLOSED: BIDIR transform certificate")
    return BuildResult(t.float(), ti.float())
