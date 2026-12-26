"""Stage I: interleave, paired SPD chart, bidirectional shear, sign folds, diagonal balance."""

import torch

from . import shear as ms
from .mx import strict


def _metric_error(wb, qwb, mqq, mqx, mxx):
    tr = lambda a, m, c: torch.einsum("rbi,bij,rbj->b", a, m, c)
    err = tr(qwb, mqq, qwb) - 2 * tr(qwb, mqx, wb) + tr(wb, mxx, wb)
    den = tr(wb, mxx, wb).clamp_min(torch.finfo(torch.float64).tiny)
    return err / den


def project(v):
    lo = v.amin(-1, keepdim=True) - 0.125
    hi = v.amax(-1, keepdim=True) + 0.125
    for _ in range(80):
        m = (lo + hi) / 2
        mask = (v - m).clamp(-0.125, 0.125).sum(-1, keepdim=True) > 0
        lo, hi = torch.where(mask, m, lo), torch.where(mask, hi, m)
    return (v - (lo + hi) / 2).clamp(-0.125, 0.125)


def trial_loss(w, x, log2):
    """Fixed pre-D target. Accumulate sufficient statistics for exact block losses."""
    from . import mx, one_code

    sf = log2.float().exp2().repeat_interleave(4, 1).flatten()
    nb = w.size(1) // 32
    v = w.float() / sf
    q = mx.encode(v)[0]
    meta = one_code.build_metadata(v.bfloat16(), q)
    xx = torch.zeros(nb, 32, 32, dtype=torch.float64, device=x.device)
    yy = torch.zeros_like(xx)
    yx = torch.zeros_like(xx)
    for row in x.split(128):
        z = (row.float() * sf).bfloat16()
        a = one_code.select(z, mx, meta)
        orig = row.double().view(-1, nb, 32).transpose(0, 1)
        y = a.double().view(-1, nb, 32).transpose(0, 1)
        xx += orig.mT @ orig
        yy += y.mT @ y
        yx += y.mT @ orig
    return _metric_error(w.double().view(-1, nb, 32), q.double().reshape(-1, nb, 32), yy, yx, xx)


def fit(w, x):
    """Propose eight subgroup shifts and backtrack against a single pre-D target."""
    n = w.shape[1] // 32

    def gram(a):
        blocks = a.double().reshape(-1, n, 8, 4)
        return torch.einsum("rbgi,rbgj->bgij", blocks, blocks)

    # Nearest encoding estimates the two risks for the proposed direction.
    cx = torch.zeros(n, 8, 4, 4, device=w.device, dtype=torch.float64)
    ce = torch.zeros_like(cx)
    for row in x.split(2048):
        raw = row.float()
        cx += gram(raw)
        ce += gram(strict(raw).double() - raw.double())
    q = strict(w.float()).bfloat16()
    rx = (gram(w) * ce.mT).sum((-1, -2)) / len(x)
    rw = (gram(q.double() - w.double()) * cx.mT).sum((-1, -2)) / len(x)
    eps = (2**-12) * (rx + rw).median(-1, keepdim=True).values
    num, den = rx + eps, rw + eps
    valid = ((num > 0) & (den > 0)).all(-1, keepdim=True)
    v = torch.log2(torch.where(valid, num, 1.0) / torch.where(valid, den, 1.0))
    u = torch.where(valid, project((v - v.mean(-1, keepdim=True)) / 8), 0.0)

    # All three losses use one-code A4 and the same unscaled X and W.
    jf, jh, j0 = [trial_loss(w, x, step) for step in (u, u / 2, torch.zeros_like(u))]
    a = torch.where((jf <= j0)[:, None], u, torch.where((jh <= j0)[:, None], u / 2, 0.0))
    assert torch.isfinite(jf + jh + j0).all() and a.sum(-1).abs().max() < 1e-8
    return a.float()


def sign_bank(dev):
    rnd = torch.Generator().manual_seed(0)
    s = torch.randint(0, 2, (8, 32), generator=rnd).float() * 2 - 1
    s[0] = 1.0
    s[:, -1] = s[:, :-1].prod(-1)
    assert (s.prod(-1) == 1).all()
    return s.to(dev)


def risk(w, x):
    # Full within-block output loss, including weight / activation cross term.
    n = w.shape[1] // 32
    reshape = lambda v: v.float().view(-1, n, 32).transpose(0, 1)
    wt, qt = reshape(w), reshape(strict(w))

    def gram(a, b):
        return a.mT @ b

    ww, qq, qw = gram(wt, wt), gram(qt, qt), gram(qt, wt)
    losses = []
    for sub in x.chunk(2):
        xx, yy = reshape(sub), reshape(strict(sub))
        tr = lambda a, b: (a * b).sum((-1, -2))
        losses.append(
            (tr(ww, gram(xx, xx)) + tr(qq, gram(yy, yy)) - 2 * tr(qw, gram(yy, xx))).clamp_min(
                1.0e-15
            )
        )
    return torch.stack(losses)


def balanced(w, x, width):
    dev = w.device
    base = ms.build_transform(x, w, strict, dev, chunk=width)
    t, ti = choose_basis(w, x, width, base.t, base.ti)
    v = ms.apply_weight(w, ti)
    z = torch.cat([ms.apply_activation(a, t) for a in x.split(8192)])
    return {"transform": t, "inverse": ti, "serb_log2": fit(v, z)}


def choose_basis(w, x, width, forward, inverse):
    dev = w.device
    h = ms.hadamard32(dtype=torch.float32, device=dev)
    # An even sign pattern before H32 is orthogonal, independent of scale.
    # Choose a single change per native block only if both C4 folds benefit.
    t = forward.clone()
    ti = inverse.clone()
    samples = x.view(-1, width, x.size(-1))[:, ::32].reshape(-1, x.size(-1))
    for j, s in enumerate(sign_bank(dev)):
        rot = (h * s) @ h.T
        a, b = (rot @ forward, inverse @ rot.T) if j else (forward, inverse)
        loss = risk(ms.apply_weight(w, b), ms.apply_activation(samples, a))
        if j == 0:
            ref = loss
            best = loss.new_ones(loss.size(1))
        else:
            ratio = (loss / ref).amax(0)
            ok = ratio < best
            t[ok] = a[ok]
            ti[ok] = b[ok]
            best = torch.minimum(best, ratio)
    assert float((t @ ti - torch.eye(32, device=dev)).abs().max()) < 1.0e-4

    return t, ti


def reorder(x):
    return x.unflatten(-1, (32, -1)).transpose(-2, -1).contiguous().flatten(-2)


def transformed_input(x: torch.Tensor, state: dict) -> torch.Tensor:
    z = ms.apply_activation(x, state["transform"])
    sf = torch.exp2(state["serb_log2"].to(z.device).repeat_interleave(4, 1).reshape(-1))
    return (z.float() * sf).to(torch.bfloat16)


def view(raw, w, a):
    v = ms.apply_weight(w, a["inverse"]).float() / torch.exp2(
        a["serb_log2"].repeat_interleave(4, 1).reshape(-1)
    )
    z = torch.cat([transformed_input(x, a) for x in raw.split(8192)])
    return z, v
