"""Bidirectional, volume-preserving shear fit across two calibration folds."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from . import algebra as shared

BLOCK = 32
ABS = 2.0**-30
TIE = 2.0**-24
RADIUS = 1.0 / 8.0
INVERSE_LIMIT = 2.0**-18

hadamard32 = shared.hadamard32
apply_activation = shared.apply_activation
apply_weight = shared.apply_weight


@dataclass
class BuildResult:
    t: torch.Tensor
    ti: torch.Tensor
    diagnostics: dict


def _rho(m: torch.Tensor) -> torch.Tensor:
    return (2.0**-12) * torch.diagonal(m, dim1=-2, dim2=-1).mean(-1) + ABS


def _joint_activation(h: torch.Tensor, ce: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(BLOCK, dtype=h.dtype, device=h.device)
    rho = _rho(h)
    hr = h + rho[..., None, None] * eye
    return (hr @ ce @ hr) / (torch.diagonal(h, dim1=-2, dim2=-1).mean(-1) + rho)[..., None, None]


def _joint_weight(c: torch.Tensor, he: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(BLOCK, dtype=c.dtype, device=c.device)
    rho = _rho(c)
    cr = c + rho[..., None, None] * eye
    return (cr @ he @ cr) / (torch.diagonal(c, dim1=-2, dim2=-1).mean(-1) + rho)[..., None, None]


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

    # The R_n denominator uses fold-only threshold exactly as frozen.
    fold_threshold = delta_fold / scale[..., None]
    fold_soft = torch.sign(target) * (target.abs() - fold_threshold).clamp_min(0.0)
    rn = v[..., 1].square().sum(-1) / (fold_soft[..., 1].square().sum(-1) + ABS)
    nonnormal = torch.linalg.matrix_norm(
        g @ g.transpose(-1, -2) - g.transpose(-1, -2) @ g, ord="fro"
    ) / (torch.linalg.matrix_norm(g, ord="fro").square() + ABS)
    return (
        g,
        gi,
        {
            "soft_norm_before_min_mean_max": [
                float(norm.min()),
                float(norm.mean()),
                float(norm.max()),
            ],
            "radial_factor_min_mean_max": [
                float(factor.min()),
                float(factor.mean()),
                float(factor.max()),
            ],
            "k_fro_max": float(torch.linalg.matrix_norm(k, ord="fro").max()),
            "directed_retention_min_mean_max": [float(rn.min()), float(rn.mean()), float(rn.max())],
            "nonnormality_min_mean_max": [
                float(nonnormal.min()),
                float(nonnormal.mean()),
                float(nonnormal.max()),
            ],
            "qhat_min": float(qhat.min()),
            "pair_coordinates_per_block": int(2 * ii.numel()),
            "batched_lu_inverse": 1,
            "candidate_matrix_functions": 0,
        },
    )


@torch.no_grad()
def build_transform(
    x_cpu: torch.Tensor,
    w: torch.Tensor,
    strict_fn: Callable,
    device,
    chunk: int = 2048,
    power=1.0,
    with_g=True,
) -> BuildResult:
    start = time.perf_counter()
    a_clean, b_clean, _, _ = shared.clean_grams(x_cpu, w, device)
    p0, p0i, _, _ = shared.anchor_from_grams(a_clean, b_clean)
    if power != 1.0:
        p0 = shared.spd_pow(p0, power)
        p0i = shared.spd_pow(p0i, power)
    chart_s = time.perf_counter() - start
    blocks = p0.shape[0]
    r = hadamard32(device=device)
    if x_cpu.shape[0] % chunk or x_cpu.shape[0] < 2 * chunk:
        raise RuntimeError("activation rows do not preserve exact sequence folds")

    c = torch.zeros((2, blocks, BLOCK, BLOCK), dtype=torch.float64, device=device)
    ce = torch.zeros_like(c)
    kx = torch.zeros_like(c)
    counts = torch.zeros(2, dtype=torch.float64, device=device)
    scan0 = time.perf_counter()
    for sequence_index, raw in enumerate(x_cpu.split(chunk)):
        fold = sequence_index & 1
        xb = raw.to(device).double().reshape(-1, blocks, BLOCK)
        y = torch.einsum("nbi,bji->nbj", xb, p0)
        z = torch.einsum("nbi,ji->nbj", y, r)
        ex = torch.einsum("nbi,ij->nbj", strict_fn(z.float()).double() - z, r)
        c[fold] += torch.einsum("nbi,nbj->bij", y, y)
        ce[fold] += torch.einsum("nbi,nbj->bij", ex, ex)
        kx[fold] += torch.einsum("nbi,nbj->bij", ex, y)
        counts[fold] += y.shape[0]
    c /= counts[:, None, None, None]
    ce /= counts[:, None, None, None]
    kx /= counts[:, None, None, None]

    wb = w.to(device).double().reshape(w.shape[0], blocks, BLOCK)
    v = torch.einsum("mbi,bij->mbj", wb, p0i)
    u = torch.einsum("mbi,ji->mbj", v, r)
    ew = torch.einsum("mbi,ij->mbj", strict_fn(u.float()).double() - u, r)
    h = torch.stack(
        [torch.einsum("mbi,mbj->bij", v[f::2], v[f::2]) / v[f::2].shape[0] for f in (0, 1)]
    )
    he = torch.stack(
        [torch.einsum("mbi,mbj->bij", ew[f::2], ew[f::2]) / ew[f::2].shape[0] for f in (0, 1)]
    )
    kw = torch.stack(
        [torch.einsum("mbi,mbj->bij", v[f::2], ew[f::2]) / v[f::2].shape[0] for f in (0, 1)]
    )
    scan_s = time.perf_counter() - scan0

    solve0 = time.perf_counter()
    g, gi, solve_diag = solve_bidir(c, h, kx, kw)
    if not with_g:
        g = gi = torch.eye(BLOCK, dtype=p0.dtype, device=device).expand_as(p0)
    t = r @ g @ p0
    ti = p0i @ gi @ r.T
    solve_s = time.perf_counter() - solve0
    eye = torch.eye(BLOCK, dtype=torch.float64, device=device)
    inv = float((t @ ti - eye).abs().max())
    det = float(torch.linalg.slogdet(g).logabsdet.abs().max())
    cond = torch.linalg.cond(g)
    if not torch.isfinite(t).all() or not torch.isfinite(ti).all() or inv > INVERSE_LIMIT:
        raise RuntimeError("NUMERICAL_CLOSED: BIDIR transform certificate")
    ja = torch.stack([_joint_activation(h[f], ce[f]) for f in (0, 1)])
    jw = torch.stack([_joint_weight(c[f], he[f]) for f in (0, 1)])
    return BuildResult(
        t.float(),
        ti.float(),
        {
            "t_build_s": time.perf_counter() - start,
            "shared_chart_s": chart_s,
            "anchor_direct_strict_replay_s": scan_s,
            "pair_solve_lu_s": solve_s,
            "pass_count_for_T": 1,
            "blocks": blocks,
            "fold_counts": [int(counts[0]), int(counts[1])],
            "inverse_inf": inv,
            "g_logdet_abs": det,
            "g_condition_max": float(cond.max()),
            "joint_activation_fro_mean": float(torch.linalg.matrix_norm(ja, ord="fro").mean()),
            "joint_weight_fro_mean": float(torch.linalg.matrix_norm(jw, ord="fro").mean()),
            "per_block_python_loop": False,
            "forbidden_state_reads": [],
            **solve_diag,
        },
    )
