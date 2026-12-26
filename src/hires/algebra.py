"""Determinant-normalized SPD chart and canonical block algebra."""

from __future__ import annotations

import math

import torch

BLOCK = 32
GRAM_RIDGE = 0.01
ABS_RIDGE = 2.0**-30
CAP_KAPPA = 8.0
TIE = 2.0**-24


def _sym(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


def hadamard32(*, dtype=torch.float64, device=None) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < BLOCK:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    h = h / math.sqrt(BLOCK)
    if float(torch.linalg.slogdet(h).sign) < 0:
        h = h.clone()
        h[0].neg_()
    return h


def _fix_vector_signs(v: torch.Tensor) -> torch.Tensor:
    """Largest-absolute coordinate is positive; torch.argmax owns low-index ties."""
    out = v.clone()
    for j in range(out.shape[1]):
        i = int(torch.argmax(out[:, j].abs()))
        if float(out[i, j]) < 0:
            out[:, j].neg_()
    return out


def _canonical_repeated_basis(v: torch.Tensor) -> torch.Tensor:
    """Projected-standard-basis QR in increasing coordinate order."""
    p = _sym(v @ v.T)
    cols = []
    tiny = 2.0**-40
    for i in range(p.shape[0]):
        q = p[:, i].clone()
        for z in cols:
            q = q - z * torch.dot(z, q)
        n = torch.linalg.vector_norm(q)
        if float(n) > tiny:
            cols.append(q / n)
            if len(cols) == v.shape[1]:
                break
    if len(cols) != v.shape[1]:
        raise RuntimeError("repeated-root projected-basis rank failure")
    return _fix_vector_signs(torch.stack(cols, 1))


def canonical_eigh(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Descending deterministic FP64 symmetric eigendecomposition."""
    shape = x.shape
    n = shape[-1]
    flat = _sym(x.double()).reshape(-1, n, n)
    vals, vecs = torch.linalg.eigh(flat)
    vals = vals.flip(-1)
    vecs = vecs.flip(-1)
    # Non-degenerate batches take only deterministic sign fixing.  Repeated
    # spaces use the frozen projected-standard-basis construction.
    out = []
    for bi in range(flat.shape[0]):
        vb = vecs[bi].clone()
        start = 0
        while start < n:
            stop = start + 1
            while stop < n and abs(float(vals[bi, stop] - vals[bi, start])) <= TIE:
                stop += 1
            if stop - start > 1:
                vb[:, start:stop] = _canonical_repeated_basis(vb[:, start:stop])
            start = stop
        out.append(_fix_vector_signs(vb))
    return vals.reshape(*shape[:-2], n), torch.stack(out).reshape(*shape[:-2], n, n)


def project_zero_sum_box(x: torch.Tensor, bound: float) -> torch.Tensor:
    """Exact breakpoint-sorted Euclidean projection, fixed low-index ties."""
    if bound < 0:
        raise ValueError("negative box")
    original = x.shape
    rows = x.detach().double().cpu().reshape(-1, x.shape[-1])
    projected = []
    for row in rows:
        a = [float(z) for z in row]
        events = []
        for i, z in enumerate(a):
            events.append((z - bound, 0, i))  # enter linear interval
            events.append((z + bound, 1, i))  # exit to lower cap
        events.sort(key=lambda z: (z[0], z[2], z[1]))
        active = set()
        high = len(a)
        low = 0
        sum_active = 0.0
        prev = -math.inf
        tau = None
        k = 0
        while k < len(events):
            point = events[k][0]
            if active:
                candidate = (sum_active + (high - low) * bound) / len(active)
                if candidate >= prev and candidate <= point:
                    tau = candidate
                    break
            same = []
            while k < len(events) and events[k][0] == point:
                same.append(events[k])
                k += 1
            for _, kind, i in same:
                if kind == 0:
                    high -= 1
                    active.add(i)
                    sum_active += a[i]
                else:
                    active.remove(i)
                    sum_active -= a[i]
                    low += 1
            prev = point
        if tau is None:
            if not active:
                tau = 0.5 * (min(a) + max(a))
            else:
                tau = (sum_active + (high - low) * bound) / len(active)
        y = torch.tensor([max(-bound, min(bound, z - tau)) for z in a], dtype=torch.float64)
        # Only remove floating residual from the lowest free coordinate.
        residual = float(y.sum())
        free = torch.nonzero(y.abs() < bound, as_tuple=False).flatten()
        if abs(residual) > 0 and free.numel():
            y[int(free[0])] -= residual
        projected.append(y)
    return torch.stack(projected).reshape(original).to(dtype=x.dtype, device=x.device)


def _reconstruct(vals: torch.Tensor, vecs: torch.Tensor) -> torch.Tensor:
    return _sym(vecs @ torch.diag_embed(vals) @ vecs.transpose(-1, -2))


def spd_pow(x: torch.Tensor, power: float) -> torch.Tensor:
    vals, vecs = canonical_eigh(x)
    if not torch.isfinite(vals).all() or float(vals.min()) <= 0:
        raise RuntimeError("non-SPD matrix function")
    return _reconstruct(vals.pow(power), vecs)


def determinant_normalize(x: torch.Tensor) -> torch.Tensor:
    vals, _ = canonical_eigh(x)
    if float(vals.min()) <= 0:
        raise RuntimeError("DN input not SPD")
    scale = torch.exp(-vals.log().mean(-1))
    return _sym(scale[..., None, None] * x.double())


def cap_spd(x: torch.Tensor, kappa: float = CAP_KAPPA) -> torch.Tensor:
    vals, vecs = canonical_eigh(x)
    if float(vals.min()) <= 0:
        raise RuntimeError("Cap input not SPD")
    logs = project_zero_sum_box(vals.log(), 0.5 * math.log(kappa))
    return _reconstruct(logs.exp(), vecs)


def activation_gram(x_cpu: torch.Tensor, device, chunk: int = 2048) -> torch.Tensor:
    blocks = x_cpu.shape[1] // BLOCK
    gram = torch.zeros((blocks, BLOCK, BLOCK), dtype=torch.float64, device=device)
    count = 0
    for z in x_cpu.split(chunk):
        xb = z.to(device).double().reshape(-1, blocks, BLOCK)
        gram += torch.einsum("nbi,nbj->bij", xb, xb)
        count += xb.shape[0]
    return gram / count


def clean_grams(x_cpu: torch.Tensor, w: torch.Tensor, device):
    a0 = activation_gram(x_cpu, device)
    blocks = w.shape[1] // BLOCK
    wb = w.to(device).double().reshape(w.shape[0], blocks, BLOCK)
    b0 = torch.einsum("mbi,mbj->bij", wb, wb) / w.shape[0]
    eye = torch.eye(BLOCK, dtype=torch.float64, device=device)
    da = GRAM_RIDGE * torch.diagonal(a0, dim1=-2, dim2=-1).mean(-1) + ABS_RIDGE
    db = GRAM_RIDGE * torch.diagonal(b0, dim1=-2, dim2=-1).mean(-1) + ABS_RIDGE
    return _sym(a0 + da[:, None, None] * eye), _sym(b0 + db[:, None, None] * eye), a0, b0


def anchor_from_grams(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mx = determinant_normalize(a)
    bi = spd_pow(b, -1.0)
    mw = determinant_normalize(bi)
    m0 = 0.5 * (mx + mw)
    p0 = cap_spd(spd_pow(m0, -0.5), CAP_KAPPA)
    p0i = spd_pow(p0, -1.0)
    r = hadamard32(device=a.device)
    t0 = r @ p0
    t0i = p0i @ r.T
    return p0, p0i, t0, t0i


def apply_activation(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    xb = x.reshape(*shape[:-1], -1, BLOCK)
    return (
        torch.einsum("...bi,bji->...bj", xb.float(), t.to(x.device).float())
        .reshape(shape)
        .to(torch.bfloat16)
    )


def apply_weight(w: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
    wb = w.reshape(w.shape[0], -1, BLOCK)
    return (
        torch.einsum("mbi,bij->mbj", wb.float(), ti.to(w.device).float())
        .reshape_as(w)
        .to(torch.bfloat16)
    )
