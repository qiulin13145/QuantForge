"""Stage II: dual moments, conditional ordering and row-certified discrete refinement."""

import torch

from . import mx as api
from .mx import propagate


def gram(x):
    d = x.shape[-1]
    h = torch.zeros(d, d, device=x.device)
    for t in x.split(8192):
        y = t.float()
        h.addmm_(y.T, y)
    return h.div_(len(x))


def metric(h):
    a = h.clone()
    a.diagonal().add_(0.5 * h.diagonal().mean())
    return a


def causal(w, a):
    inv = torch.cholesky_inverse(torch.linalg.cholesky(a))
    u = torch.linalg.cholesky(inv, upper=True)
    u.div_(u.diagonal().clone()[:, None])
    u.diagonal().fill_(1.0)

    return propagate(w, u)


def polish(w, a, state):
    # One displacement per output row and Block-32, then exact full-row test
    # against the simultaneous changes. Exponents are fixed during refinement.
    q, c, e = state
    q = q.float()
    scale = a.diagonal()
    for _ in range(3):
        gradient = (q - w) @ a
        z = (q - gradient / scale).unflatten(1, (-1, 32))
        ci = api.nearest_codes(z, e)
        delta = api.decode_codes(ci, e).flatten(1) - q
        score = (delta * (2 * gradient + delta * scale)).unflatten(1, (-1, 32))
        j = score.argmin(-1, keepdim=True)
        dc = delta.unflatten(1, (-1, 32))
        d = torch.zeros_like(dc).scatter_(-1, j, dc.gather(-1, j)).flatten(1)
        agree = (d * (2 * gradient + d @ a)).sum(-1) < 0
        q.add_(d * agree[:, None])
    c = api.nearest_codes(q.unflatten(1, (-1, 32)), e)
    assert torch.equal(q, api.decode_codes(c, e).flatten(1))
    return q.bfloat16(), c.flatten(1), e


def normalized_gram(z):
    # Bounded row influence, unit average trace. No extra examples.
    h = torch.zeros(z.size(1), z.size(1), device=z.device)
    for chunk in z.split(8192):
        f = chunk.float()
        y = torch.nn.functional.normalize(f, dim=-1)
        h.addmm_(y.T, y)
    return h.mul_(z.size(1) / len(z))


def moments(z):
    h = gram(z)
    a = metric(h)
    b = metric(normalized_gram(z) * h.diagonal().mean())
    return (a + b) * 0.5


def reconstruct(w, z):
    h = moments(z)
    importance = torch.cholesky_inverse(torch.linalg.cholesky(h)).diagonal().reciprocal()
    v = importance.view(-1, 32)
    blocks = v.sum(1).argsort(descending=True, stable=True)
    ix = (
        v.argsort(dim=1, descending=True, stable=True)
        + 32 * torch.arange(len(v), device=w.device)[:, None]
    )[blocks].flatten()
    t = w[:, ix].contiguous()
    g = h[ix][:, ix].contiguous()
    q, c, e = polish(t, g, causal(t, g))
    ib = blocks.argsort()
    rev = ix.argsort()
    return q[:, rev], c[:, rev], e[:, ib]
