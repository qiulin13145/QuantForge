"""Stage III: two residual directions and a bounded minimax full-vocabulary/Top-2 KL fit."""

import torch

from .layers import first_calls, out_hidden, replace_hidden, to_dev


def stats(r, y, t):
    y = y.float()
    u = r.float() + y
    v = r.float() + t.float()
    dot = lambda a, b: (a * b).sum(-1)
    uu = dot(u, u).clamp_min(1.0e-20)
    vv = dot(v, v).clamp_min(1.0e-20)
    p = y - u * (dot(u, y) / uu).unsqueeze(-1)
    h = dot(p, p) / uu
    g = dot(p, t.float() - y) / (uu * vv).sqrt()
    return torch.stack([x.sum(dtype=torch.float64) for x in (h, g)])


def direction(s):
    assert torch.isfinite(s).all() and (s[:, 0] > 0).all()
    b = s[:, 1] / s[:, 0]
    step = b[0].sign() * b.abs().min() if b.prod() > 0 else b.new_zeros(())
    assert (s[:, 0] * step.square() - 2 * s[:, 1] * step <= 1.0e-10).all()
    assert step > -1
    return step


def local(student, teacher, ids, policy=None):
    """Compare teacher and student branches on identical student hidden states."""
    dev = student.device
    buf = first_calls(student, ids, dev)
    profiles = []
    raw = []
    for i, (layer, ref) in enumerate(zip(student.model.layers, teacher.model.layers)):
        ref.to(dev)
        capture = {}

        def grab(key, capture=capture):
            def fn(m, args):
                capture[key] = args[0]

            return fn

        def args(m, a, k, capture=capture):
            capture.update(a=a, k=k)

        def output(key, capture=capture):
            def fn(m, a, value):
                capture[key] = value

            return fn

        s = layer.self_attn
        post = hasattr(layer, "post_feedforward_layernorm")
        if post:
            handles = [
                s.register_forward_pre_hook(args, with_kwargs=True),
                layer.post_attention_layernorm.register_forward_hook(output("y")),
                layer.mlp.register_forward_pre_hook(grab("x")),
                layer.post_feedforward_layernorm.register_forward_hook(output("ym")),
            ]
        else:
            handles = [
                layer.input_layernorm.register_forward_pre_hook(grab("r")),
                s.register_forward_pre_hook(args, with_kwargs=True),
                s.o_proj.register_forward_hook(output("y")),
                layer.post_attention_layernorm.register_forward_pre_hook(grab("rm")),
                layer.mlp.register_forward_pre_hook(grab("x")),
                layer.mlp.down_proj.register_forward_hook(output("ym")),
            ]
        stat = torch.zeros(2, 2, 2, device=dev, dtype=torch.float64)
        nxt = []
        for j, (a, kw) in enumerate(buf):
            y = out_hidden(layer(*to_dev(a, dev), **to_dev(kw, dev)))
            t = out_hidden(ref.self_attn(*capture["a"], **capture["k"]))
            tm = ref.mlp(capture["x"])
            if post:
                t = ref.post_attention_layernorm(t)
                tm = ref.post_feedforward_layernorm(tm)
                capture["r"] = capture["a"][0] if capture["a"] else capture["k"]["hidden_states"]
                capture["rm"] = capture["x"]
            measure = stats if policy is None else policy.observe
            stat[0, j % 2] += measure(capture["r"], capture["y"], t)
            stat[1, j % 2] += measure(capture["rm"], capture["ym"], tm)
            nxt.append(replace_hidden(a, kw, y.cpu().bfloat16()))
            capture.clear()
        for h in handles:
            h.remove()
        buf = nxt
        ref.cpu()
        estimator = direction if policy is None else policy.estimate
        beta = torch.stack([estimator(q) for q in stat])
        profiles.append(beta)
        raw.append(stat.tolist())
    return torch.stack(profiles).float().cpu(), raw


def logits(model, x):
    return model.lm_head(x).float()


def representation(model, x):
    return model.model(input_ids=x[None].to(model.device), use_cache=False).last_hidden_state[
        0, :-1
    ]


class Accumulate:
    def __init__(self, model, beta, step=None, policy=None):
        self.policy = policy
        dev = model.device
        self.tmp = {}
        self.hooks = []
        self.step = step.to(dev) if step is not None else None
        self.beta = beta.float().to(dev)
        self.values = [None, None]
        self.final = None
        for i, l in enumerate(model.model.layers):
            if hasattr(l, "post_feedforward_layernorm"):
                self.pair(i, 0, l, l.post_attention_layernorm)
                self.pair(i, 1, l.mlp, l.post_feedforward_layernorm)
            else:
                self.pair(i, 0, l.input_layernorm, l.self_attn.o_proj)
                self.pair(i, 1, l.post_attention_layernorm, l.mlp.down_proj)
        self.hooks.append(model.model.norm.register_forward_pre_hook(self.inject))

    def pair(self, i, j, norm, head):
        def stash(m, a):
            self.tmp[i, j] = a[0]

        def record(m, a, y):
            y = y.float()
            r = self.tmp.pop((i, j)).float()
            if self.policy is None:
                u = r + y
                scale = (u * y).sum(-1, keepdim=True) / (u * u).sum(-1, keepdim=True).clamp_min(
                    1.0e-24
                )
                p = self.beta[i, j] * (y - u * scale)
            else:
                p = self.policy.direction(r, y, self.beta[i, j])
            self.values[j] = (p if i == 0 else self.values[j].float() + p).bfloat16()

        self.hooks.extend(
            (norm.register_forward_pre_hook(stash), head.register_forward_hook(record))
        )

    def inject(self, m, args):
        x = args[0]
        if self.step is not None:
            a, b = self.values
            self.values = [None, None]
            if self.policy is not None:
                return (self.policy.finalize(x, a, b, self.step), *args[1:])
            z = (x.float() + a.float() * self.step[0] + b.float() * self.step[1]).to(x.dtype)
            return (z, *args[1:])
        self.final = (x, *self.values)
        self.values = [None, None]

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def get_step(h, g):
    bag = [h.new_zeros(2)]
    for i in range(2):
        j = 1 - i
        for t in (-1.0, 1.0):
            a = h.new_zeros(2)
            a[i] = t
            a[j] = (-(g[j] + h[i, j] * t) / h[j, j].clamp_min(1.0e-32)).clamp(-1, 1)
            bag.append(a)
    a = -torch.linalg.pinv(h, hermitian=True) @ g
    if (a.abs() <= 1).all():
        bag.append(a)
    return min(bag, key=lambda a: float(0.5 * a @ h @ a + a @ g))


def jacobian(st, x, v):
    norm = st.model.norm
    eps = norm.variance_epsilon
    r = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    y = r * (v - x * (x * v).mean(-1, keepdim=True) * r.square()) * norm.weight.float()
    return logits(st, y.bfloat16())


def minimax(h, g):
    """Minimize the worst normalized quadratic on the box, including both endpoints."""
    h = h.cpu()
    g = g.cpu()

    def solution(r):
        return get_step(r * h[0] + (1 - r) * h[1], r * g[0] + (1 - r) * g[1])

    def cost(x):
        return (g @ x) + 0.5 * ((h @ x) @ x)

    l = 0.0
    r = 1.0
    candidates = [g.new_zeros(2), solution(l), solution(r)]
    for _ in range(48):
        m = (l + r) / 2
        x = solution(m)
        a, b = cost(x)
        if a > b:
            l = m
        else:
            r = m
        candidates.append(x)
    v = min(candidates, key=lambda a: float(cost(a).max()))
    assert torch.isfinite(v).all() and (v.abs() <= 1).all() and (cost(v) <= 1.0e-12).all()
    return v.float(), cost(v)


def reduced(a, b, dirs):
    idx = a.topk(2, dim=-1).indices
    pick = lambda v: v.gather(1, idx)
    return (pick(a), pick(b), [pick(v) for v in dirs])


def fit(m, t, ids, beta, policy=None):
    """Fit on sparse next-token positions. t holds the teacher's normalized states."""
    dev = m.device
    cap = Accumulate(m, beta, policy=policy)
    h = torch.zeros(2, 2, 2, dtype=torch.float64, device=dev)
    g = h.new_zeros(2, 2)
    kl = h.new_zeros(2)
    n = 0
    for i, x in enumerate(ids):
        sl = slice(i % 8, None, 8)
        target = t[i].to(dev)[sl]
        ref = representation(m, x)[sl]
        xx, a, b = [v[0, :-1][sl].float() for v in cap.final]
        cap.final = None
        for j in range(0, len(xx), 64):
            s = slice(j, j + 64)
            rec = (
                logits(m, target[s]),
                logits(m, ref[s]),
                [jacobian(m, xx[s], v[s]) for v in (a, b)],
            )
            contrast = reduced(*rec) if policy is None else policy.contrast(*rec)
            for o, (y, z, u) in enumerate((rec, contrast)):
                p = y.log_softmax(-1)
                q = z.log_softmax(-1)
                kl[o] += (p.exp() * (p - q)).sum(dtype=torch.float64)
                u = [v - (q.exp() * v).sum(-1, keepdim=True) for v in u]
                for k in range(2):
                    g[o, k] += ((q.exp() - p.exp()) * u[k]).sum(dtype=torch.float64)
                    for l in range(2):
                        h[o, k, l] += (q.exp() * u[k] * u[l]).sum(dtype=torch.float64)
            n += len(rec[0])
    cap.close()
    assert (kl > 0).all()
    h = (h + h.mT) * 0.5 / kl[:, None, None]
    g /= kl[:, None]
    if policy is None:
        a, cost = minimax(h, g)
    else:
        a = policy.solve_step(h, g)
        v = a.to(g)
        cost = g @ v + 0.5 * ((h @ v) @ v)
    return a, {
        "tokens": n,
        "step": a.tolist(),
        "relative": cost.tolist(),
        "risk": (kl / n).tolist(),
        "h": h.tolist(),
        "g": g.tolist(),
    }


def examine(st, te, ids, p, step):
    dev = st.device
    result = {k: torch.zeros(2, 6, device=dev, dtype=torch.float64) for k in ("one", "rank")}
    for i, x in enumerate(ids):
        ref = te[i].to(dev)
        last = []

        def check(m, a, last=last):
            last.append(a[0].detach())

        hook = st.model.norm.register_forward_pre_hook(check)
        ys = representation(st, x)
        handles = Accumulate(st, p, step)
        yy = representation(st, x)
        handles.close()
        hook.remove()
        assert len(last) == 2 and torch.equal(*last)
        for k, y in [("one", ys), ("rank", yy)]:
            o = result[k][i % 2]
            o[2] += torch.nn.functional.cosine_similarity(y.float(), ref.float(), dim=-1).sum(
                dtype=torch.float64
            )
            for j in range(0, len(ref), 128):
                s = slice(j, j + 128)
                u = logits(st, ref[s])
                v = logits(st, y[s])
                a = u.log_softmax(-1)
                b = v.log_softmax(-1)
                o[0] += (a.exp() * (a - b)).sum(dtype=torch.float64)
                o[1] += (a.argmax(-1) != b.argmax(-1)).sum()
                o[3] += len(a)
                x0, x1, _ = reduced(u, v, [])
                p0 = x0.log_softmax(-1)
                p1 = x1.log_softmax(-1)
                o[4] += (p0.exp() * (p0 - p1)).sum(dtype=torch.float64)
                o[5] += (x1[:, 0] < x1[:, 1]).sum()
    return {
        k: {
            "kl": (v[:, 0] / v[:, 3]).tolist(),
            "disagree": (v[:, 1] / v[:, 3]).tolist(),
            "cosine": (v[:, 2] / v[:, 3]).tolist(),
            "n": v[:, 3].tolist(),
            "binary": (v[:, 4] / v[:, 3]).tolist(),
            "flip": (v[:, 5] / v[:, 3]).tolist(),
        }
        for k, v in result.items()
    }


def single_direction(risks, j):
    """Solve the restricted one-dimensional minimax problem including boundary points."""
    a, b = [h[j][j] for h in risks["h"]]
    c, d = [g[j] for g in risks["g"]]
    candidates = [0.0, -1.0, 1.0]
    if a:
        candidates.append(-c / a)
    if b:
        candidates.append(-d / b)
    if a != b:
        candidates.append(2 * (d - c) / (a - b))

    def risk(z):
        return max(0.5 * a * z * z + c * z, 0.5 * b * z * z + d * z)

    step = torch.zeros(2)
    step[j] = min((v for v in candidates if abs(v) <= 1), key=risk)
    return step
