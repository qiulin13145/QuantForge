"""E2M1 codes, E8M0 scales, and Block-32 error feedback."""

import torch

MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def strict_exponents(blocks, clip_ratio: float = 1.0):
    """Canonical E8M0 exponent for (..., 32) E2M1 blocks."""
    import torch

    maximum = blocks.float().abs().amax(dim=-1) * float(clip_ratio)
    safe = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
    exponent = (torch.floor(torch.log2(safe)) - 2.0).clamp(-127, 127)
    return torch.where(maximum > 0, exponent, torch.full_like(exponent, -127)).to(torch.int16)


def nearest_codes(blocks, exponents):
    """Encode strict E2M1 values using supplied E8M0 exponents."""
    import torch

    scales = torch.pow(torch.tensor(2.0, device=blocks.device), exponents.float())
    midpoints = torch.tensor(MIDPOINTS, device=blocks.device)
    index = torch.bucketize((blocks.float() / scales[..., None]).abs(), midpoints, right=True)
    negative = blocks < 0
    return index.to(torch.uint8) | (negative.to(torch.uint8) << 3)


def decode_codes(codes, exponents):
    """Decode strict E2M1/E8M0 blocks. No candidate-owned FP residual exists."""
    import torch

    if codes.dtype != torch.uint8:
        raise TypeError("codes must be uint8")
    magnitudes = torch.tensor(MAGNITUDES, device=codes.device)
    scales = torch.pow(torch.tensor(2.0, device=codes.device), exponents.float())
    index = (codes & 7).long()
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    return magnitudes[index] * sign * scales[..., None]


def strict(z):
    x = z.unflatten(-1, (-1, 32))
    e = strict_exponents(x)
    return decode_codes(nearest_codes(x, e), e).reshape_as(z).to(z.dtype)


def encode(x):
    z = x.float().unflatten(-1, (-1, 32))
    e = strict_exponents(z)
    c = nearest_codes(z, e)
    return decode_codes(c, e).reshape_as(x).bfloat16(), c.flatten(-2), e


def propagate(w, U, group=128):
    rows, d = w.shape
    assert d % 32 == 0 and group % 32 == 0
    x = w.float().clone()
    codes = torch.empty_like(x, dtype=torch.uint8)
    exps = torch.empty(rows, d // 32, dtype=torch.int16, device=w.device)
    edges = torch.tensor(MIDPOINTS, device=x.device)
    mag = torch.tensor(MAGNITUDES, device=x.device)
    for lo in range(0, d, group):
        hi = min(lo + group, d)
        errors = torch.empty_like(x[:, lo:hi])
        for l in range(lo, hi, 32):
            r = l + 32
            tile = x[:, l:r].contiguous()
            e = strict_exponents(tile)
            exps[:, l // 32] = e
            scale = torch.exp2(e.float())
            if x.is_cuda:
                from .feedback_gpu import block

                block(
                    tile, U[l:r, l:r].contiguous(), scale, codes[:, l:r], errors[:, l - lo : r - lo]
                )
            else:
                for j in range(32):
                    v = tile[:, j]
                    idx = torch.bucketize((v / scale).abs(), edges, right=True)
                    codes[:, l + j] = idx.to(torch.uint8) | ((v < 0).byte() << 3)
                    q = mag[idx] * torch.where(v < 0, -1.0, 1.0) * scale
                    err = v - q
                    errors[:, l + j - lo] = err
                    tile[:, j:] -= err[:, None] * U[l + j, l + j : r]
            if r < hi:
                x[:, r:hi].addmm_(errors[:, l - lo : r - lo], U[l:r, r:hi], alpha=-1)
        if hi < d:
            x[:, hi:].addmm_(errors, U[lo:hi, hi:], alpha=-1)
    decoded = decode_codes(codes.unflatten(-1, (-1, 32)), exps).reshape_as(w).bfloat16()
    assert torch.isfinite(decoded).all() and codes.max() <= 15
    return decoded, codes, exps
