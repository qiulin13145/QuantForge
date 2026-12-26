"""HiRes exact one-site strict-E2M1 activation encoder."""

from __future__ import annotations

import torch

BLOCK = 32
CANONICAL_CODES = 16


def build_metadata(transformed_weight: torch.Tensor, quantized_weight: torch.Tensor):
    """Build FP32 block G/K and diagnostic H from installed BF16 values."""
    if transformed_weight.shape != quantized_weight.shape or transformed_weight.ndim != 2:
        raise ValueError("HiRes weight capture shape mismatch")
    if int(transformed_weight.shape[1]) % BLOCK:
        raise ValueError("HiRes weight width is not Block-32 aligned")
    rows, columns = map(int, transformed_weight.shape)
    groups = columns // BLOCK
    weight = transformed_weight.float().reshape(rows, groups, BLOCK).permute(1, 0, 2)
    quantized = quantized_weight.float().reshape(rows, groups, BLOCK).permute(1, 0, 2)
    error = weight - quantized
    gram = torch.bmm(quantized.transpose(1, 2), quantized)
    cross = torch.bmm(quantized.transpose(1, 2), error)
    error_gram = torch.bmm(error.transpose(1, 2), error)
    if not bool(
        torch.isfinite(gram).all()
        and torch.isfinite(cross).all()
        and torch.isfinite(error_gram).all()
    ):
        raise RuntimeError("HiRes metadata is nonfinite")
    return {"G": gram.float(), "K": cross.float(), "H": error_gram.float()}


def select(x, api, metadata, mode: str, *, validate_finite: bool = True, observe=None):
    """Choose baseline or one coordinate/code using the exact frozen-exponent score."""
    if mode not in ("candidate", "anti"):
        raise ValueError("HiRes mode must be candidate or anti")
    if not torch.is_floating_point(x) or int(x.shape[-1]) % BLOCK:
        raise ValueError("HiRes requires floating input with Block-32 final dimension")
    if validate_finite and not bool(torch.isfinite(x).all()):
        raise ValueError("HiRes input contains NaN or infinity")
    blocks = x.reshape(*x.shape[:-1], -1, BLOCK)
    groups = int(blocks.shape[-2])
    gram, cross = metadata["G"], metadata["K"]
    if tuple(gram.shape) != (groups, BLOCK, BLOCK) or tuple(cross.shape) != tuple(gram.shape):
        raise ValueError("HiRes metadata does not match activation blocks")

    exponent = api.strict_exponents(blocks)
    base_codes = api.nearest_codes(blocks, exponent)
    q0 = api.decode_codes(base_codes, exponent)
    source = blocks.float()
    d0 = q0 - source
    gd0 = torch.einsum("gij,...gj->...gi", gram, d0)
    kx = torch.einsum("gij,...gj->...gi", cross, source)
    gradient = gd0 - kx if mode == "candidate" else gd0 + kx

    code_shape = (1,) * exponent.ndim + (CANONICAL_CODES,)
    legal_codes = torch.arange(CANONICAL_CODES, dtype=torch.uint8, device=x.device).reshape(
        code_shape
    )
    legal_codes = legal_codes.expand(*exponent.shape, CANONICAL_CODES)
    legal_values = api.decode_codes(legal_codes, exponent)
    delta = legal_values[..., None, :] - q0[..., :, None]
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    scores = 2.0 * delta * gradient[..., :, None] + delta.square() * diagonal[..., :, None]
    best_score, flat_index = scores.flatten(start_dim=-2).min(dim=-1)
    accepted = best_score < 0  # baseline/no-change wins every zero tie
    coordinate = torch.div(flat_index, CANONICAL_CODES, rounding_mode="floor")
    code = flat_index.remainder(CANONICAL_CODES).to(torch.uint8)
    chosen_value = legal_values.gather(-1, code.long().unsqueeze(-1)).squeeze(-1)
    base_at_site = q0.gather(-1, coordinate.unsqueeze(-1)).squeeze(-1)
    chosen_value = torch.where(accepted, chosen_value, base_at_site)
    decoded = q0.scatter(-1, coordinate.unsqueeze(-1), chosen_value.unsqueeze(-1))
    selected_codes = base_codes.scatter(
        -1,
        coordinate.unsqueeze(-1),
        torch.where(
            accepted, code, base_codes.gather(-1, coordinate.unsqueeze(-1)).squeeze(-1)
        ).unsqueeze(-1),
    )
    changed = selected_codes != base_codes
    if validate_finite and bool((changed.sum(dim=-1) > 1).any()):
        raise AssertionError("HiRes changed more than one code in a Block-32")
    output = decoded.reshape_as(x).to(x.dtype)
    del scores, delta, legal_values, gradient
    if observe is not None:
        observe(
            {
                "source": source,
                "q0": q0,
                "decoded": decoded,
                "exponent": exponent,
                "selected_exponent": exponent,
                "base_codes": base_codes,
                "selected_codes": selected_codes,
                "accepted": accepted,
                "coordinate": coordinate,
                "code": code,
                "best_score": torch.where(accepted, best_score, torch.zeros_like(best_score)),
                "gd0": gd0,
                "kx": kx,
            }
        )
    return output
