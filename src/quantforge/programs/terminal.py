"""Interpreter callbacks for across-layer measurements and final-state interventions."""

import torch

from hires import recovery

from ..protocol import require


def checked(x, shape):
    require(
        torch.is_tensor(x) and x.shape == shape and bool(torch.isfinite(x).all()),
        "Invalid terminal output",
    )
    return x


class Policy:
    def __init__(self, program):
        self.program = program

    def observe(self, r, y, target):
        return checked(self.program("observe", r.float(), y.float(), target.float()), (2,))

    def estimate(self, folds):
        return checked(self.program("estimate", folds).float(), ())

    def direction(self, r, y, scale):
        return checked(self.program.online("direction", (r, y), scale).float(), y.shape)

    def contrast(self, teacher, student, dirs):
        a, b, i, j = self.program("contrast", teacher, student, *dirs)
        require(
            a.ndim == 2 and a.shape[0] == teacher.shape[0] and 2 <= a.shape[1] <= teacher.shape[1],
            "Bad contrast",
        )
        return checked(a, a.shape), checked(b, a.shape), [checked(v, a.shape) for v in (i, j)]

    def solve_step(self, h, g):
        return checked(self.program("solve_step", h, g).float(), (2,)).cpu()

    def finalize(self, x, a, b, step):
        y = self.program.online("finalize", (x.float(), a.float(), b.float()), step)
        return checked(y.to(x.dtype), x.shape)


@torch.no_grad()
def install_terminal(model, teacher, ids, program, separate=False):
    """Calibration folds remain disjoint from risk fitting and verification."""
    policy = Policy(program)
    n = len(ids) // 4
    require(n >= 2, "Use at least eight calibration windows")
    beta, _ = recovery.local(model, teacher, ids[: 2 * n], policy)
    dev = model.device
    model.cpu()
    teacher.to(dev)
    targets = [recovery.representation(teacher, x).cpu() for x in ids[2 * n :]]
    teacher.cpu()
    model.to(dev)
    step, _ = recovery.fit(model, targets[:n], ids[2 * n : 3 * n], beta, policy)
    recovery.Accumulate(model, beta, step, policy)
    return beta, step, check_distribution(model, ids[3 * n :], targets[n:], separate)


def check_distribution(model, ids, targets, separate):
    from torch.nn.functional import kl_div

    dev = model.device
    count = 0
    out = {"kl": 0.0, "contrast_kl": 0.0}
    for row, t in zip(ids[int(separate) :: 2], targets[int(separate) :: 2], strict=True):
        count += 1
        a = recovery.representation(model, row)
        for i in range(0, len(a), 64):
            y = recovery.logits(model, t[i : i + 64].to(dev))
            z = recovery.logits(model, a[i : i + 64])
            yt, zt, _ = recovery.reduced(y, z, [])
            for k, u, v in (("kl", y, z), ("contrast_kl", yt, zt)):
                out[k] += float(
                    kl_div(v.log_softmax(-1), u.log_softmax(-1), log_target=True, reduction="sum")
                )
    return {k: v / (count * (ids.size(1) - 1)) for k, v in out.items()}
